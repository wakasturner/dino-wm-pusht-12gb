# Patches to upstream DINO-WM

For [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) at `0a9492f`. They let the PushT planning eval run on a
12 or 16 GB GPU with the environment upstream pins. None of them changes the planning method.

| patch | file | what it does | why |
|---|---|---|---|
| 0001 | `env/__init__.py` | imports the MuJoCo-based point-maze env only if MuJoCo is installed | the import runs for every environment, so PushT would need MuJoCo too |
| 0002 | `models/dino.py` | loads the DINOv2 code at commit `81b2b64` | newer DINOv2 code uses `X \| None` type hints, which fail on the pinned Python 3.9 |
| 0003 | `planning/cem.py` | scores CEM's 300 candidate plans in chunks of `PLAN_WM_CHUNK` | one attention tensor for all 300 takes 6.2 GiB |
| 0004 | `models/visual_world_model.py` | decodes images in chunks of `PLAN_DECODE_CHUNK` | memory; the decoder only draws pictures and does not affect success |

The candidates in 0003 are independent of each other, so chunking changes nothing beyond floating-point rounding.

Comments inside the patches point to `plannability/notes/install_gotchas.md` G9 to G13. Those are our internal notes; this
table is their public version (G9 and G10: 0001, G11: 0002, G12: 0003, G13: 0004).

The patches contain lines of upstream code, which is MIT-licensed: see [`LICENSE.dino_wm`](../LICENSE.dino_wm).
