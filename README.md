# SaliencyLab

**SaliencyLab** is a tool used for studying visual scenes/media and generating saliency maps, based on[1].

This repository provides a command-line interface to generate saliency maps for research purposes.

---

## Requirements

- Python
- NumPy
- Matplotlib
- OpenCV (`cv2`)
- `pySaliencyMap` (by Akisato Kimura)

---

## Usage

Run the following command:

```bash
python makeSMaps.py
```

This script processes an image file from the default input directory (`./data/`) and generates three types of output:
- **`im_saliency_bin_map`**: A binary (thresholded) version of the saliency map.
- **`im_saliency_map`**: A grayscale saliency map.
- **`im_salient_region`**: A filtered version of the original image, based on the binarized saliency map.


--- 

References:

    [1] L. Itti, C. Koch, E. Niebur, A Model of Saliency-Based Visual Attention for Rapid Scene Analysis, IEEE Transactions on Pattern Analysis and Machine Intelligence, Vol. 20, No. 11, pp. 1254-1259, Nov 1998.