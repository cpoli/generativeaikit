Scores and Langevin sampling
----------------------------

The score of a density is all a diffusion model learns. These examples start from Tweedie's formula, which turns the score into a denoiser, and Anderson's reverse-time SDE, then fit scores by implicit and denoising score matching, and sample with annealed Langevin dynamics. Most of them run on an eight-component Gaussian ring, whose exact score is known in closed form.
