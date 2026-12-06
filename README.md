<h1 align="center">Caustic Canvas</h1>

<p align="center">A WebGPU light-painting tool that shapes a lens to cast your brushstrokes onto a 3D scene.</p>

<p align="center">
  <a href="https://guoren0830.github.io/CausticCanvas/"><strong>Live demo</strong></a> &nbsp;·&nbsp;
  <a href="#run-locally">Run locally</a>
</p>

![Time-lapse of two koi painted in warm light, recolored in blue and green, and viewed from above the harbor](docs/media/koi-warm-to-cool.gif)

<p align="center"><em>Editor time-lapse · Painting the koi in amber, then brushing in jade and violet with the same lens.</em></p>

## Gallery

<table>
  <tr>
    <td width="46%" valign="top">
      <a href="docs/media/lotus-harbor.webp"><img src="docs/media/lotus-harbor.webp" alt="Two luminous koi swim between moored boats and a pink lotus viewed from above"></a><br>
      <a href="docs/media/vermilion-scroll.webp"><img src="docs/media/vermilion-scroll.webp" alt="Overhead close-up of red and turquoise koi beside a rowboat"></a>
    </td>
    <td width="54%" valign="top">
      <a href="docs/media/phosphorescent-harbor.webp"><img src="docs/media/phosphorescent-harbor.webp" alt="Blue and green beams illuminate the cove beyond a dark breakwater"></a><br>
      <a href="docs/media/iris-at-the-wharf.webp"><img src="docs/media/iris-at-the-wharf.webp" alt="Violet and gold light spills across the water between a sailboat and the wharf"></a><br>
      <a href="docs/media/scarlet-crossing.webp"><img src="docs/media/scarlet-crossing.webp" alt="Close view of a scarlet and gold koi curving past a wooden skiff"></a>
    </td>
  </tr>
</table>

## How it works

[![The solver compares refracted light with the painted target and updates the lens vertices. The renderer projects beam footprints onto surfaces and ray-marches a 3D light grid to draw the beams in air.](docs/media/light-pipeline.webp)](docs/media/light-pipeline.webp)

Adam fits the lens on a coarse grid, then refines a mesh of 2.1 million triangles. A separate RGB filter lets the artist change the palette while keeping the fitted lens.

**Performance.** After one brushstroke in Smuggler’s Cove, 666 fine-grid preview updates averaged **202.6 ms** each at 1280 × 720 on an RTX 4060 Laptop GPU. Three training steps took **164.2 ms** per update and scene rendering took **19.1 ms**.

### Preview and export

In the preview, each lens triangle sends light in one direction, leaving gaps between some footprints on the wooden planks. **Smooth projection** traces a single ray at each shared vertex so neighboring footprints meet along the same edge.

[![Matched close-ups of the same boardwalk. The preview shows scattered points of light. The smooth export covers the planks continuously, with fine bright streaks across the wood.](docs/media/preview-vs-export.webp)](docs/media/preview-vs-export.webp)

## Run locally

Use Node.js 22.12 or later and a browser with WebGPU enabled.

```sh
git clone https://github.com/GuoRen0830/CausticCanvas.git
cd CausticCanvas
npm ci
npm run dev
```

Open the URL printed by Vite. Start in Smuggler’s Cove or import a GLB, glTF, or OBJ model with its companion files.

- **Paint.** Choose a light direction, then sketch in **Draw the light**. Brush over a stroke with **Recolor** to change its hue or **Relight** to adjust its exposure.
- **Frame the shot.** Drag to look around, fly with **WASD**, and pick a focus point. **Export** saves a PNG up to 4096 px on its long edge.

## Credits

**Zi Yang, Yunzhe Deng, and Qingying Li** · University of Pennsylvania · CIS 5650 GPU Programming and Architecture

Optics references · [End-to-end Surface Optimization for Light Control](https://doi.org/10.1145/3732284) · [Computational Caustic Design for Surface Light Source](https://doi.org/10.1109/TVCG.2025.3633081)

Scene credits · [Smuggler’s Cove — Poly Haven](https://polyhaven.com/collections/smugglers_cove)
