# Third-Party Notices

## Clinica (ARAMIS Lab)

The following files in `packages/dicom2bids/src/adni_dicom2bids/` include code or conversion-error lists ported or adapted from [Clinica](https://github.com/aramis-lab/clinica):

- `packages/dicom2bids/src/adni_dicom2bids/metadata/known_errors.py`
- `packages/dicom2bids/src/adni_dicom2bids/metadata/visit_matching.py`
- `packages/dicom2bids/src/adni_dicom2bids/utils/qc_selection.py`

Clinica is distributed under the MIT License:

```text
MIT License

Copyright (c) 2016-2026 ARAMIS Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Other Open-Source Dependencies

`bids-flowline` also integrates or depends on open-source software installed via Conda/PyPI (`pixi.lock`), including:

- **dcm2niix** (BSD-3-Clause)
- **BIDS Validator** (MIT)
- **DVC** (Apache-2.0)
- **Pixi** (BSD-3-Clause)
- **pydicom**, **nibabel**, **NumPy**, **Polars**, **PyArrow**, **Pandas**, **PyYAML**, **Hatchling**, **pytest**, **Ruff**

Each third-party dependency retains its respective upstream license.
