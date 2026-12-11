# Perp-Neg Guidance for Forge Neo (prototype)

A negative prompt that works at **CFG 1**, on any model Forge Neo can sample. It is a port of what ComfyUI's `PerpNegGuider` node does ([Perp-Neg, arXiv 2304.04968](https://arxiv.org/abs/2304.04968)).

**Status: prototype.** The arithmetic and the Forge plumbing are tested on the CPU with a toy model. On a real model it has been run on Ideogram 4.6 dev only (12 steps, CFG 1); the numbers in this file come from there.

## What it does

A distilled model runs at CFG 1. There Forge skips the negative pass and ignores the negative prompt. With this extension on, each step predicts the negative prompt and the empty prompt as well, and combines the three predictions:

```
pos  = positive - empty
neg  = negative - empty
perp = neg - (<neg, pos> / |pos|²) · pos
out  = positive - scale · perp
```

`perp` is the part of the negative prompt's direction that is sideways to what the prompt asks for. The positive prediction is not extrapolated, so the model stays at CFG 1. It is the same as ordinary CFG `1 + scale` against the negative prompt with the part of the push that lies along the prompt's own direction taken out.

Nothing in it depends on the architecture: it works on model outputs only.

## Cost

| CFG | Model passes per step |
| --- | --- |
| 1, extension off | 1 |
| 1, extension on | 3 |
| above 1, extension off | 2 |
| above 1, extension on | 3 |

The extra passes run one after another, not in one batch.

With **Auto** on (the default) the extra passes stop once the negative prompt has done its work, which on Ideogram 4.6 dev is after 6 or 7 of 12 steps. A picture then takes about twice the time of one made without the extension, not nearly three times.

## Use

Put the folder into `extensions` and restart the webui. Open **Perp-Neg Guidance**, tick **Enable**, and type what you do not want into the ordinary **negative prompt box**. Forge greys that box out at CFG 1; the extension un-greys it while it is enabled.

| Setting | Default | |
| --- | --- | --- |
| Negative scale | 1.0 | How hard to push away from the negative prompt. The ComfyUI workflow this was made for uses 1. 0 switches the extension off. |
| Start, End | 0, 1 | Guide only this part of the steps. Lowering End saves the extra passes of the late steps. |
| Auto | on | Stop guiding by itself once the push has faded. See below. |
| Apply to the Hires. fix pass | on | The Hires. fix pass uses its own negative prompt and its own CFG. |
| Debug info | off | Print one line per picture to the console. Not remembered: it is off at every start. |

The settings are written to the image's generation parameters and read back from them.

The extension prints nothing to the console unless **Debug info** is ticked. With it, each picture gets one line:

```
Perp-Neg: guided 7 of 12 steps (+14 passes), stopped by Auto; overlap 0.26, push 1.17x
```

- `guided 7 of 12 steps (+14 passes)`: how many steps were guided and how many extra model passes that cost. A sampler that runs the model twice per step counts each run.
- `stopped by Auto`: Auto ended the guiding. With Auto on and no stop, the line ends in `still 45% of peak`: the push had only come down that far by the last step.
- `overlap`: how much of the negative prompt's direction the prompt already covers. Near 1 means the two say nearly the same and there is almost nothing to push away from.
- `push`: the size of the push next to the prompt's own pull, on average over the guided steps.

When the extension is on but does nothing (an empty negative prompt, Negative scale 0, Start not below End), Debug info says `Perp-Neg: not applied:` and the reason.

## Auto

The three predictions differ most while the picture is being laid out and agree more and more after that. On Ideogram 4.6 dev the push of step 6 is about a tenth of the push of step 1, and after that it changes almost nothing, while each guided step costs the same two extra passes.

With Auto on, guiding stops once the push has fallen below a tenth of the largest push of the pass. The share is taken from the pass itself, so it needs no setting per model or per number of steps. End still applies: guiding stops at whichever comes first. Debug info shows whether Auto stopped.

Measured on Ideogram 4.6 dev: Auto stopped after 5 of 8 steps, 6 or 7 of 12, and 8 to 10 of 20. Next to the picture with every step guided, the picture with Auto differed by 0.3 to 2.5 brightness levels out of 255 on average, which is hard to see without flipping between the two. A negative prompt against film grain left 0 to 4 % more grain at 12 steps and 9 % more at 20.

A picture made with Auto has `Perp-Neg auto stop` in its generation parameters. One made by this extension without that key was made with every step guided, and reading its parameters back unticks Auto.

## Writing the negative prompt

The first steps do nearly all of the work, and there a prompt is a rough picture, not a list of things. A bare noun such as `boots` is predicted as a product shot on a white background, so pushing away from it also pushes away from "bright": pictures came out darker, in every one of 17 seeds.

It works better to describe the scene with the unwanted thing in it. Against `A photo of an old fisherman sitting on a log` the negative prompt `A photo of an old fisherman in boots sitting on a log` removed the boots more reliably than `boots` did, and did not darken the picture.

A negative prompt for a look (`film grain, grainy`) works as it is.

Starting late does not work on a distilled model: with Start at 0.7 nothing changes at all. On Ideogram 4.6 dev even skipping the first step weakens the negative prompt noticeably.

## Above CFG 1

The extension also works above CFG 1. Forge's own negative prediction is reused, one empty-prompt pass is added, and the result is the node's at that cfg: `empty + cfg · (pos - scale · perp)`. The prompt is then guided against the empty prompt, and the negative prompt only pushes sideways.

Steps that Forge runs without the negative prompt on purpose (Skip Early CFG, NGMS) are left alone.

## Differences from the ComfyUI node

- The projection is taken per image. The node sums it over the whole batch, so the images of one batch share one coefficient.
- Reference images of an editing model are seen by all three passes. In ComfyUI that depends on which conditioning the references were attached to.
- The arithmetic runs in float32.

## With other extensions

- **NegPiP, NAG.** The extra passes are sent as unconditional rows, the way Forge sends its own negative pass, and their conditioning is built by the same Forge functions. By their source both extensions leave such rows alone; neither combination has been run.
- **Neo-Krea2-NAG's unlock of the negative prompt box** and this one stack when NAG's folder sorts before this one's, which it does under the folder names of the two repositories.
- **Other post-CFG extensions.** The extension adds a correction to Forge's result and does not replace it, so a function before or after it in the chain keeps its effect.
- **ControlNet and inpainting models.** Their conditioning is passed to the extra passes.

## Not done

- Step caches (Spectrum and the like) count model calls per step. The extra passes will confuse them; not tested.
- Models sampled in context windows (video) are not handled; the extension stands down on them.
- Start and End count Forge's nominal steps, so in img2img and Hires. fix at a denoising strength below 1 they cover a larger share than they say.
- Auto's share of one tenth is calibrated on Ideogram 4.6 dev. On other models it has not been checked.

## License

[AGPL-3.0](LICENSE), as Forge Neo itself. Copyright (C) 2026 aoleg.
