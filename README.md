# Face Align

Landmark-based similarity alignment that normalizes face crops without a heavy vision stack.

Part of the **Vision Labs** collection: small, auditable, local-first computer-vision tools.

## Consent, privacy and scope

This project is **local-first** and designed for images you are allowed to process.
It does not scrape the web, identify strangers, or upload data anywhere.

- Use only with informed, revocable consent from every subject.
- Keep embeddings and metadata on hardware you control.
- Run `face-bias-audit` before using any threshold on real people.
- Do not use this project for covert surveillance, law-enforcement targeting,
  or decisions that affect a person's rights, safety, or access to services.

## Install

```bash
pip install -e ".[test]"
```

## Quick start

```python
from face_align.align import fit_similarity, normalize_face

matrix = fit_similarity(landmarks_four_points)
aligned = normalize_face(image, landmarks_four_points, size=112)
```



## Test

```bash
pytest -q
```

## License

MIT — see [LICENSE](LICENSE).
