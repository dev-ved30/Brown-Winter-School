# Brown Winter School

## ReLU Playground

[index.html](index.html) is an interactive companion to slides 22–32 and the [Desmos ReLU demo](https://www.desmos.com/calculator/di0ch6ibft). It's a single web page that runs entirely in the browser.

Live: https://dev-ved30.github.io/Brown-Winter-School/

- **Generate new data** draws a random three-piece function plus noise.
- Fit it by hand with a 2- or 3-neuron ReLU network.
- **Optimize from sliders** runs Adam on MSE and writes the best parameters back.

To run it locally, open `index.html` in a browser.

## More modalities or more data? A simple multimodal transient classifier

[Exercise.ipynb](Exercise.ipynb) trains two small classifiers on the ZTF Bright Transient Survey. One sees only the light curve. The other also sees contextual information and a reference image. Same data, same training, same head; the notebook compares their test macro F1 and confusion matrices, then suggests changing the amount of training data to ask which helps more: more modalities or more data. It is inspired by ORACLE-1 ([Shah et al. 2025](https://arxiv.org/abs/2501.01496)) and ORACLE-2 ([Shah et al. 2026](https://arxiv.org/abs/2607.00228)). [bts_dataset.py](bts_dataset.py) loads the data.

Download `train_PS_ZTF.parquet` and `test_PS_ZTF.parquet`, then set `DATA_DIR` in the notebook to the folder they are in:

```bash
pip install gdown
gdown --folder https://drive.google.com/drive/folders/1g7KBbTqmSHshTd3u-hruWfALEzJ6bvqi -O data/BTS_public
```

Requires `torch`, `polars`, `astropy`, `scikit-learn` and `matplotlib`.
