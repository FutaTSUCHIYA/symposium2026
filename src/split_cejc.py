"""CEJC を会話セッション単位で train / valid / test に分割する。

時間比 8:1:1（会話.csv の「会話時間」= 分）を目標とし、
話者はセッション（C001, T015 等）単位で割り当てるため、
valid / test に含まれる話者IDは train に出現しない。
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import pandas as pd

ENCODING = "cp932"
META_CONV = Path("/db/CEJC/metaInfo/個別ファイル/会話.csv")
META_SPK = Path("/db/CEJC/metaInfo/個別ファイル/話者・会話対応表.csv")
RATIOS = {"train": 0.8, "valid": 0.1, "test": 0.1}
SPLITS = ("train", "valid", "test")


def _session_id(conversation_id: str) -> str:
	return conversation_id.split("_", 1)[0]


def _conversation_files(cejc_dir: Path, conversation_id: str) -> list[Path]:
	files = [
		cejc_dir / f"{conversation_id}-luu.csv",
		cejc_dir / f"{conversation_id}-transUnit.csv",
	]
	files.extend(sorted(cejc_dir.glob(f"{conversation_id}_*_mel.pt")))
	files.extend(sorted(cejc_dir.glob(f"{conversation_id}_*_embeddings.pt")))
	return files


def load_metadata(cejc_dir: Path) -> tuple[dict[str, float], dict[str, list[str]], dict[str, set[str]]]:
	conv_df = pd.read_csv(META_CONV, encoding=ENCODING)
	spk_df = pd.read_csv(META_SPK, encoding=ENCODING)
	conv_df["会話ID"] = conv_df["会話ID"].astype(str)
	conv_df["会話時間"] = pd.to_numeric(conv_df["会話時間"], errors="coerce")

	avail = {p.stem.replace("-transUnit", "") for p in cejc_dir.glob("*-transUnit.csv")}

	sess_convs: dict[str, list[str]] = defaultdict(list)
	conv_duration: dict[str, float] = {}
	for cid in sorted(avail):
		row = conv_df[conv_df["会話ID"] == cid]
		if row.empty:
			raise ValueError(f"会話.csv に会話IDがありません: {cid}")
		conv_duration[cid] = float(row.iloc[0]["会話時間"])
		sess_convs[_session_id(cid)].append(cid)

	sess_duration = {s: sum(conv_duration[c] for c in cs) for s, cs in sess_convs.items()}

	sess_speakers: dict[str, set[str]] = defaultdict(set)
	for _, row in spk_df.iterrows():
		cid = str(row["会話ID"])
		if cid not in conv_duration:
			continue
		sess_speakers[_session_id(cid)].add(str(row["話者ID"]))

	return conv_duration, dict(sess_convs), dict(sess_speakers)


def assign_sessions(sess_duration: dict[str, float]) -> dict[str, list[str]]:
	total = sum(sess_duration.values())
	targets = {k: total * RATIOS[k] for k in SPLITS}
	cur = {k: 0.0 for k in SPLITS}
	assign: dict[str, list[str]] = {k: [] for k in SPLITS}

	for sess, dur in sorted(sess_duration.items(), key=lambda x: -x[1]):
		best_split = max(
			SPLITS,
			key=lambda s: (
				max(0.0, targets[s] - (cur[s] + dur)) - 2 * max(0.0, (cur[s] + dur) - targets[s]),
				1 if s != "train" else 0,
			),
		)
		assign[best_split].append(sess)
		cur[best_split] += dur

	return assign


def build_split_manifest(cejc_dir: Path) -> dict:
	conv_duration, sess_convs, sess_speakers = load_metadata(cejc_dir)
	sess_duration = {s: sum(conv_duration[c] for c in cs) for s, cs in sess_convs.items()}
	assign = assign_sessions(sess_duration)

	total = sum(sess_duration.values())
	manifest: dict = {
		"ratios": RATIOS,
		"unit": "minutes (会話.csv の会話時間)",
		"total_duration": total,
		"splits": {},
	}
	for split in SPLITS:
		convs = [c for s in assign[split] for c in sess_convs[s]]
		dur = sum(conv_duration[c] for c in convs)
		speakers = sorted({spk for s in assign[split] for spk in sess_speakers.get(s, set())})
		manifest["splits"][split] = {
			"sessions": sorted(assign[split]),
			"conversations": sorted(convs),
			"duration": dur,
			"duration_ratio": dur / total if total else 0.0,
			"num_sessions": len(assign[split]),
			"num_conversations": len(convs),
			"speakers": speakers,
		}

	train_spk = set(manifest["splits"]["train"]["speakers"])
	for split in ("valid", "test"):
		overlap = train_spk & set(manifest["splits"][split]["speakers"])
		if overlap:
			raise RuntimeError(f"train と {split} で話者が重複: {sorted(overlap)[:10]}")

	return manifest


def apply_split(cejc_dir: Path, manifest: dict, dry_run: bool = False) -> None:
	for split in SPLITS:
		dest = cejc_dir / split
		if not dry_run:
			dest.mkdir(parents=True, exist_ok=True)

	for split in SPLITS:
		dest = cejc_dir / split
		for cid in manifest["splits"][split]["conversations"]:
			for src in _conversation_files(cejc_dir, cid):
				if not src.exists():
					raise FileNotFoundError(f"分割対象ファイルがありません: {src}")
				target = dest / src.name
				if dry_run:
					continue
				if target.exists():
					target.unlink()
				shutil.move(str(src), str(target))


def main() -> None:
	parser = argparse.ArgumentParser(description="CEJC を train/valid/test に分割")
	parser.add_argument(
		"--cejc-dir",
		type=Path,
		default=Path("data/input/CEJC"),
		help="CEJC データディレクトリ",
	)
	parser.add_argument(
		"--manifest",
		type=Path,
		default=Path("data/input/CEJC/cejc_split.json"),
		help="分割結果の JSON 出力先",
	)
	parser.add_argument("--dry-run", action="store_true", help="ファイルを移動せずマニフェストのみ生成")
	args = parser.parse_args()

	cejc_dir = args.cejc_dir.resolve()
	manifest = build_split_manifest(cejc_dir)

	args.manifest.parent.mkdir(parents=True, exist_ok=True)
	args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

	print(f"manifest: {args.manifest}")
	for split in SPLITS:
		s = manifest["splits"][split]
		print(
			f"  {split}: {s['num_sessions']} sessions, {s['num_conversations']} convs, "
			f"{s['duration']:.1f} min ({100 * s['duration_ratio']:.1f}%)"
		)

	if not args.dry_run:
		apply_split(cejc_dir, manifest, dry_run=False)
		print(f"files moved under: {cejc_dir}/{{train,valid,test}}/")


if __name__ == "__main__":
	main()
