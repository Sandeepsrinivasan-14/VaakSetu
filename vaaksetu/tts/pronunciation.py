"""A neural character transducer for written Tamil TTS fields."""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

# Identify character spans that need pronunciation. Field values and their
# spoken forms are produced by the neural model, not by this segmentation.
FIELD = re.compile(
    r"[A-Za-z0-9._+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|[A-Z][A-Z0-9]*(?:[-@#][A-Z0-9]+)+"
    r"|₹?\+?\d+(?:[,:/-]\d+)*(?:\.\d+)?[%°]?"
    r"|[A-Za-z]+(?:-[A-Za-z]+)*"
    r"|ஃப|\+"
    r"|[αβγµ]"
)
DATE = re.compile(r"(\d{1,2})-(\d{1,2})-(\d{4})")
VEHICLE = re.compile(r"[A-Z]+\d+-[A-Z]+-\d+")
PAD, START, END = range(3)
# Rupee amounts: the only spans the English and Hindi amount checkpoints are given.
RUPEE = re.compile(r"₹\s?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?")
# Fields that checkpoints trained with "~" components read piece by piece, so unseen values work.
EMAIL = re.compile(r"[A-Za-z0-9._+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CODE = re.compile(r"(?=.*[\d@#])[A-Z][A-Z0-9]*(?:[-@#][A-Z0-9]+)+")
TIME = re.compile(r"(\d{1,2}):(\d{2})")
NUMBER = re.compile(r"(₹)?(\+)?(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.(\d+))?(%)?")


class PronunciationModel(nn.Module):
    def __init__(self, written: str, spoken: str, width: int = 96):
        super().__init__()
        self.written = written
        self.spoken = spoken
        self.input_ids = {c: i + 3 for i, c in enumerate(written)}
        self.output_ids = {c: i + 3 for i, c in enumerate(spoken)}
        self.encoder_embedding = nn.Embedding(len(written) + 3, width, padding_idx=PAD)
        self.decoder_embedding = nn.Embedding(len(spoken) + 3, width, padding_idx=PAD)
        self.encoder = nn.GRU(width, width // 2, bidirectional=True, batch_first=True)
        self.decoder = nn.GRU(width, width, batch_first=True)
        self.output = nn.Linear(width * 2, len(spoken) + 3)
        self.width = width

    def encode(self, text_ids):
        states, _ = self.encoder(self.encoder_embedding(text_ids))
        return states, text_ids != PAD

    def scores(self, states, mask, decoder_states):
        similarity = decoder_states @ states.transpose(1, 2) / self.width**0.5
        attention = similarity.masked_fill(~mask[:, None], float("-inf")).softmax(-1)
        return self.output(torch.cat([decoder_states, attention @ states], dim=-1))

    def forward(self, text_ids, spoken_ids):
        states, mask = self.encode(text_ids)
        decoded, _ = self.decoder(self.decoder_embedding(spoken_ids))
        return self.scores(states, mask, decoded)

    @torch.inference_mode()
    def pronounce(self, text: str) -> str:
        if not all(c in self.input_ids for c in text):
            return text
        device = self.encoder_embedding.weight.device
        ids = torch.tensor([[self.input_ids[c] for c in text] + [END]], device=device)
        states, mask = self.encode(ids)
        token = torch.tensor([[START]], device=device)
        hidden = None
        chars = []
        for _ in range(100):
            decoded, hidden = self.decoder(self.decoder_embedding(token), hidden)
            token = self.scores(states, mask, decoded).argmax(-1)
            label = int(token.item())
            if label < 3:
                break
            chars.append(self.spoken[label - 3])
        return "".join(chars) or text

    def pronounce_field(self, text: str) -> str:
        date = DATE.fullmatch(text)
        if date and "^" in self.input_ids:
            return " ".join(self.pronounce(f"^{i}{part}") for i, part in enumerate(date.groups()))
        if VEHICLE.fullmatch(text) and "@" in self.input_ids:
            return " ".join(self.pronounce(f"@{char}") for char in text if char != "-")
        if "~" in self.input_ids:
            parts = self._components(text)
            if parts is not None:
                return " ".join(self.pronounce(part) for part in parts)
        return self.pronounce(text)

    @staticmethod
    def _components(text: str) -> list[str] | None:
        """Split a written field into the pieces the model reads one at a time.  Only the structure is decided
        here; every spoken piece still comes from the trained weights.  None = read the field as one string."""
        def digits(run: str) -> list[str]:
            return [f"~d{d}" for d in run]

        def number(n: int) -> list[str]:          # Tamil cardinals compose: thousands part + remainder
            thousands, rest = divmod(n, 1000)
            head = [f"~{'K' if rest else 'k'}{thousands}"] if thousands else []
            return head + ([f"~L{rest}"] if rest or not thousands else [])

        if EMAIL.fullmatch(text):
            names = {"@": "~@", ".": "~."}
            return [f"~d{t}" if t.isdigit() else names.get(t, t)
                    for t in re.findall(r"[A-Za-z]+|\d|[@.]", text)]
        if CODE.fullmatch(text) and not VEHICLE.fullmatch(text):
            return [f"~d{c}" if c.isdigit() else f"~{c}" if c in "@#" else f"~a{c}" for c in text if c != "-"]
        if time := TIME.fullmatch(text):
            hour, minute = int(time[1]), int(time[2])
            if hour >= 13 or time[1].startswith("0"):   # 24-hour clock: "fourteen thirty", "eighteen hours"
                return number(hour) + (number(minute) if minute else ["~h"])
            return number(hour) + ["~h"] + (number(minute) + ["~m"] if minute else [])
        match = NUMBER.fullmatch(text)
        if not match:
            return None
        rupee, plus, whole, fraction, percent = match.groups()
        value = int(whole.replace(",", ""))
        if plus or not (rupee or percent or fraction or "," in whole) and len(whole) >= 5:
            return (["~+"] if plus else []) + digits(whole)      # dialling codes, phone and reference numbers
        if value >= 100_000:
            return None
        parts = number(value)
        if rupee:
            paise = int(fraction.ljust(2, "0")[:2]) if fraction else 0
            return parts + ["~R"] + (number(paise) + ["~P"] if paise else [])
        if fraction:
            parts += ["~pt"] + digits(fraction)
        return parts + (["~%"] if percent else [])

    def read_amounts(self, text: str) -> str:
        """Read the ₹ amounts in `text` with this checkpoint and leave everything else as written.
        Amounts of one lakh or more have no piecewise reading and are also left as written."""
        def read(match):
            written = match.group().replace(" ", "")
            return self.pronounce_field(written) if self._components(written) else match.group()

        return RUPEE.sub(read, text)

    def normalize(self, text: str) -> str:
        return FIELD.sub(lambda match: self.pronounce_field(match.group()), text)

    @classmethod
    def load(cls, folder: Path, device: str = "cpu"):
        config = json.loads((folder / "pronunciation.json").read_text(encoding="utf-8"))
        model = cls(config["written"], config["spoken"], config["width"])
        model.load_state_dict(load_file(folder / "pronunciation.safetensors"))
        return model.to(device).eval()
