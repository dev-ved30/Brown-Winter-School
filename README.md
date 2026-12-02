# Brown Winter School

## ReLU Playground

[index.html](index.html) is an interactive companion to the neural-network introduction (slides 22–32) and the [Desmos ReLU demo](https://www.desmos.com/calculator/di0ch6ibft). It is one self-contained web page: no install, no server, and everything runs in the browser.

- Drag the vertices on the chart to build a continuous target with two or three straight pieces. Control the noise, number of samples, and random seed of the scatter.
- Choose two or three ReLU neurons and fit the samples by hand with every input weight, hidden bias, output weight, and output bias.
- Click **Optimize from sliders** to run full-batch Adam on mean squared error. The prediction, per-neuron contributions, and loss curve animate while it trains, and the best parameters are written back to the sliders. **Stop** ends early.

To open it locally, double-click `index.html`. To share a link, enable GitHub Pages for this repository (**Settings → Pages → Deploy from a branch → `main` / root**); the page will be served at `https://<user>.github.io/Brown-Winter-School/`.
