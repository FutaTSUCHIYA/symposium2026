import os
from pathlib import Path
import torch

from config import DEVICE, DATASET_DIR, INPUT_DIR
from audio_utils import get_logmelspec, get_speaker_embedding

'''
CEJC Dataset structure:
DATASET_DIR/
├── [speaker]/ (ex: C001)
│   ├── [conversation]/ (ex: C001_001)
│   │   ├── [conversation]_IC0A.wav (遠隔マイク)
│   │   ├── [conversation]_IC0B.wav (近接マイクの合成; IC0Aがない場合のみ存在)
│   │   ├── [conversation]-transUnit.csv (文字起こしデータ)
│   │   └── ... (その他のファイル)
│   └── ...
└── ...

*IC0A, IC0Bはステレオだが、whisper.load_audioもpyannote/wespeaker-voxceleb-resnet34-LMも内部でモノラル化が行われるため、そのまま渡してよい。
'''

if __name__ == "__main__":
    for speaker_dir in Path(DATASET_DIR).glob("*"):
        if not speaker_dir.is_dir():
            continue
        for conversation_dir in speaker_dir.glob("*"):
            if not conversation_dir.is_dir():
                continue
            for audio_file in conversation_dir.glob("*.wav"):
                if audio_file.name.endswith("_IC0A.wav") or audio_file.name.endswith("_IC0B.wav"):
                    mel = get_logmelspec(str(audio_file))
                    embeddings = get_speaker_embedding(str(audio_file))
                    torch.save(mel, os.path.join(INPUT_DIR, f"{conversation_dir.name}_mel.pt"))
                    torch.save(embeddings, os.path.join(INPUT_DIR, f"{conversation_dir.name}_embeddings.pt"))