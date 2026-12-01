<img width="667" height="593" alt="lab8" src="https://github.com/user-attachments/assets/4d9d4c07-f12e-40c1-a278-ec5b9a9cc351" />

# lecture9Lab8
# Lab 8 – Hybrid Computer Vision Pipeline (Traditional + AI)

**Author:** Leslie Foncham Mbunda
**Tool:** MATLAB (Image Processing Toolbox, Deep Learning Toolbox, SqueezeNet support package)

This assignment builds a simple **hybrid computer vision pipeline**:

1. A **traditional method** (K-Means colour segmentation) isolates the object of interest.
2. An **AI method** (pre-trained SqueezeNet CNN) classifies the isolated object.

The idea: traditional processing removes the background so the AI model can focus on the object.

---

## Files

| File | Description |
|------|-------------|
| `hybrid_pipeline.m` | MATLAB code for the full pipeline |
| `screenshots/figure_pipeline.png` | Figure showing all four pipeline stages |
| `screenshots/command_window.png` | Command Window output with the classification result |

---

## Result Figure

![Hybrid Pipeline Images](screenshots/figure_pipeline.png)

| Panel | What it shows |
|-------|---------------|
| Top left – **Original Image** | The input image `peppers.png` |
| Top right – **Traditional Mask (K-Means)** | Binary mask: white = pixels in cluster 2 (object), black = background |
| Bottom left – **Isolated Object** | Original image with the background set to black |
| Bottom right – **Resized Input to AI** | Isolated object resized to 227×227×3 for SqueezeNet |

---

## Section 1 – Load Image and AI Network

```matlab
targetImage = imread('peppers.png');
net = squeezenet;
```

**Explanation:**
The code loads MATLAB's built-in sample image `peppers.png` and the pre-trained **SqueezeNet** network.
SqueezeNet is a small, fast CNN trained on ImageNet (1000 classes). It gets accuracy similar to AlexNet with far fewer parameters, which makes it a good fit for quick experiments. The original image appears in the first subplot.

---

## Section 2 – Traditional Method: Colour Segmentation with K-Means

```matlab
imgLab = rgb2lab(targetImage);
ab = im2single(imgLab(:,:,2:3));
pixelLabels = imsegkmeans(ab, 2);
mask = pixelLabels == 2;
isolatedObject = targetImage;
isolatedObject(repmat(~mask, 1, 1, 3)) = 0;
```

**Explanation:**
- The image is converted from **RGB to L\*a\*b\*** colour space. The **a\*** (green–red) and **b\*** (blue–yellow) channels hold the colour information. Lightness (L\*) is ignored, so shadows and highlights affect the clustering less.
- `imsegkmeans` groups every pixel into **2 clusters** by colour.
- Cluster 2 becomes a **binary mask**, and every pixel outside the mask is set to black.

**Observation from my result:**
The mask captures most of the **red, orange and yellow peppers**. The **purple cloth background** is removed successfully. Some objects are lost, though:
- The **green peppers** and the **white garlic** fall into the background cluster, because with only 2 clusters their colours end up closer to the background than to the red/yellow peppers.
- There are small **holes** inside some peppers (bright reflections) and some small noise regions.

This shows a limitation of simple traditional segmentation: it depends on hand-chosen settings (number of clusters, which cluster is the "object") and does not understand what an object *is*.

---

## Section 3 – AI Method: Image Classification

```matlab
inputSize = net.Layers(1).InputSize;          % 227x227x3
resizedObject = imresize(isolatedObject, [inputSize(1) inputSize(2)]);
[YPred, probs] = classify(net, resizedObject);
```

**Explanation:**
SqueezeNet requires a fixed input size of **227×227×3**, so the isolated object is resized first.
`classify` then returns the **predicted class label** (`YPred`) and the **probabilities** for all 1000 ImageNet classes (`probs`).

---

## Section 4 – Results Analysis

![Command Window output](screenshots/command_window.png)

| Input | Predicted class | Confidence |
|-------|-----------------|------------|
| Isolated object (hybrid pipeline) | **[YOUR RESULT, e.g. bell pepper]** | **[xx.xx %]** |
| Original image (AI only) | **[YOUR RESULT]** | **[xx.xx %]** |

**Analysis:**
- **Traditional method's role:** K-Means is fast, needs no training, and removes the background, so less irrelevant information reaches the classifier.
- **AI method's role:** The CNN recognises *what* the object is, which a colour-based method cannot do.
- **Why combine them:** Feeding only the object region into the CNN helps it focus on the target instead of background clutter. Each method covers a weakness of the other: segmentation gives *where*, the CNN gives *what*.
- **Limitations seen here:**
  - Bad segmentation hurts the AI too. Removing the green peppers and garlic means the CNN never sees them.
  - Black-masked areas and holes create an unnatural image that the CNN did not see during training, which can *lower* confidence in some cases.
  - The image contains **several objects**, but the classifier outputs only **one label** for the whole image.
- **Possible improvements:** Use more clusters (e.g. 3–4) and merge the object clusters; clean the mask with morphological operations (`imfill`, `bwareaopen`, `imclose`); crop to the object's bounding box instead of only blacking out the background; or use an object detector (e.g. YOLO) / semantic segmentation network to find each pepper separately.

---

## Conclusion

The hybrid pipeline shows how traditional image processing and deep learning complement each other. K-Means segmentation cheaply isolates the region of interest, and the pre-trained SqueezeNet classifies it. How well the pipeline works depends heavily on segmentation quality: a good mask helps the classifier focus, while a poor mask can remove important parts of the object or add artefacts.
