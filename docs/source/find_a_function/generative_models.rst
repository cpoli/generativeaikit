Generative models
=================

Autoencoders, GANs, normalizing flows, diffusion, and models that join images, sound and text.

generativeaikit.autoencoders
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Compress data with an autoencoder
     - :class:`~generativeaikit.autoencoders.Autoencoder`, :func:`~generativeaikit.autoencoders.train_autoencoder`
     - :doc:`/api/gallery/autoencoders/deterministic/plot_03_linear_autoencoder_pca`
   * - Train a variational autoencoder
     - :class:`~generativeaikit.autoencoders.VAE`, :func:`~generativeaikit.autoencoders.train_vae`
     - :doc:`/api/gallery/autoencoders/variational/plot_09_variational_autoencoder`
   * - Bound the likelihood
     - :func:`~generativeaikit.autoencoders.elbo`, :func:`~generativeaikit.autoencoders.iwae_bound`
     - :doc:`/api/gallery/autoencoders/variational/plot_10_importance_weighted_autoencoder`
   * - Learn discrete codes
     - :class:`~generativeaikit.autoencoders.VQVAE`, :func:`~generativeaikit.autoencoders.train_vqvae`
     - :doc:`/api/gallery/autoencoders/discrete/plot_13_vq_vae`
   * - Check how many codes are used
     - :func:`~generativeaikit.autoencoders.codebook_perplexity`
     - :doc:`/api/gallery/autoencoders/discrete/plot_13_vq_vae`
   * - Learn by filling in masked patches
     - :class:`~generativeaikit.autoencoders.MAE`, :func:`~generativeaikit.autoencoders.train_mae`
     - :doc:`/api/gallery/autoencoders/masked/plot_15_masked_autoencoder`
   * - Train a restricted Boltzmann machine
     - :func:`~generativeaikit.autoencoders.init_rbm`, :func:`~generativeaikit.autoencoders.train_rbm`
     - :doc:`/api/gallery/autoencoders/energy/plot_06_contrastive_divergence`
   * - Explore a latent space
     - :func:`~generativeaikit.autoencoders.latent_traversal`
     - :doc:`/api/gallery/autoencoders/variational/plot_12_beta_vae`
   * - Score disentanglement
     - :func:`~generativeaikit.autoencoders.disentanglement_score`
     - :doc:`/api/gallery/autoencoders/variational/plot_12_beta_vae`
   * - Learn a few local features per image
     - :func:`~generativeaikit.autoencoders.train_sparse_coding`, :func:`~generativeaikit.autoencoders.sparse_codes`
     - :doc:`/api/gallery/autoencoders/deterministic/plot_16_sparse_coding`
   * - Fit PCA with a likelihood
     - :func:`~generativeaikit.autoencoders.fit_ppca`, :func:`~generativeaikit.autoencoders.ppca_log_likelihood`
     - :doc:`/api/gallery/autoencoders/variational/plot_17_probabilistic_pca`
   * - Pretrain a deep autoencoder
     - :func:`~generativeaikit.autoencoders.pretrain_stack`, :func:`~generativeaikit.autoencoders.unroll`
     - :doc:`/api/gallery/autoencoders/deterministic/plot_18_deep_autoencoder`
   * - Generate a chosen class, or learn from few labels
     - :class:`~generativeaikit.autoencoders.ConditionalVAE`, :func:`~generativeaikit.autoencoders.train_conditional_vae`
     - :doc:`/api/gallery/autoencoders/variational/plot_19_conditional_vae`
   * - Match codes to a prior without a KL term
     - :func:`~generativeaikit.autoencoders.train_wae`, :func:`~generativeaikit.autoencoders.mmd`
     - :doc:`/api/gallery/autoencoders/deterministic/plot_20_wasserstein_autoencoder`
   * - Pass gradients through a discrete choice
     - :func:`~generativeaikit.autoencoders.gumbel_softmax`
     - :doc:`/api/gallery/autoencoders/discrete/plot_21_gumbel_softmax`
   * - Stack several layers of latents
     - :class:`~generativeaikit.autoencoders.LadderVAE`, :func:`~generativeaikit.autoencoders.train_ladder_vae`
     - :doc:`/api/gallery/autoencoders/variational/plot_22_ladder_vae`

Everything else: :doc:`API reference </api/autoencoders>` · :doc:`examples </api/gallery/autoencoders/index>` · :doc:`exercises </exercises/autoencoders>`.

generativeaikit.adversarial
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Train a GAN
     - :func:`~generativeaikit.adversarial.train_gan`, :func:`~generativeaikit.adversarial.mlp_generator`, :class:`~generativeaikit.adversarial.Critic`
     - :doc:`/api/gallery/adversarial/foundations/plot_02_gan`
   * - Count the modes a GAN covers
     - :func:`~generativeaikit.adversarial.mode_coverage`
     - :doc:`/api/gallery/adversarial/dynamics/plot_07_unrolled_gan`
   * - Compute the optimal discriminator
     - :func:`~generativeaikit.adversarial.optimal_discriminator`, :func:`~generativeaikit.adversarial.jensen_shannon`
     - :doc:`/api/gallery/adversarial/foundations/plot_02_gan`
   * - Train with the Wasserstein distance
     - :func:`~generativeaikit.adversarial.gradient_penalty`, :func:`~generativeaikit.adversarial.estimate_wasserstein`
     - :doc:`/api/gallery/adversarial/dynamics/plot_09_wgan_gp`
   * - Study why GAN training oscillates
     - :func:`~generativeaikit.adversarial.dirac_gan`, :func:`~generativeaikit.adversarial.dirac_jacobian`
     - :doc:`/api/gallery/adversarial/dynamics/plot_15_r1_dirac_gan`
   * - Translate between images
     - :func:`~generativeaikit.adversarial.train_pix2pix`, :func:`~generativeaikit.adversarial.train_cyclegan`
     - :doc:`/api/gallery/adversarial/images/plot_11_pix2pix`
   * - Grow the resolution during training
     - :func:`~generativeaikit.adversarial.train_progressive`
     - :doc:`/api/gallery/adversarial/images/plot_13_progressive_growing`
   * - Control styles
     - :class:`~generativeaikit.adversarial.StyleGenerator`, :func:`~generativeaikit.adversarial.style_mix`, :func:`~generativeaikit.adversarial.truncate_w`
     - :doc:`/api/gallery/adversarial/images/plot_16_stylegan`
   * - Generate from a learned codebook
     - :func:`~generativeaikit.adversarial.train_vqgan`
     - :doc:`/api/gallery/adversarial/images/plot_18_vqgan`
   * - Adapt a classifier to an unlabelled domain
     - :func:`~generativeaikit.adversarial.train_domain_adversarial`, :func:`~generativeaikit.adversarial.grad_reverse`
     - :doc:`/api/gallery/adversarial/foundations/plot_20_domain_adversarial`
   * - Learn a readable latent code
     - :func:`~generativeaikit.adversarial.train_infogan`, :func:`~generativeaikit.adversarial.information_bound`
     - :doc:`/api/gallery/adversarial/foundations/plot_21_infogan`
   * - Learn an encoder with the generator
     - :func:`~generativeaikit.adversarial.train_bigan`
     - :doc:`/api/gallery/adversarial/foundations/plot_22_bigan`
   * - Imitate an expert without a reward
     - :func:`~generativeaikit.adversarial.train_gail`, :func:`~generativeaikit.adversarial.behavior_cloning`, :func:`~generativeaikit.adversarial.occupancy`
     - :doc:`/api/gallery/adversarial/foundations/plot_28_gail`
   * - Train with the relativistic loss, R1 and R2
     - :func:`~generativeaikit.adversarial.train_gan`, :func:`~generativeaikit.adversarial.discriminator_loss`
     - :doc:`/api/gallery/adversarial/dynamics/plot_27_relativistic_gan`
   * - Compare update rules for a two-player game
     - :func:`~generativeaikit.adversarial.quadratic_game`, :func:`~generativeaikit.adversarial.dirac_gan`
     - :doc:`/api/gallery/adversarial/dynamics/plot_24_optimistic_extragradient`
   * - Condition a discriminator or relate distant pixels
     - :class:`~generativeaikit.adversarial.ProjectionDiscriminator`, :class:`~generativeaikit.adversarial.SelfAttention2d`
     - :doc:`/api/gallery/adversarial/images/plot_23_projection_self_attention`
   * - Modulate a convolution, measure path lengths
     - :func:`~generativeaikit.adversarial.modulated_conv2d`, :class:`~generativeaikit.adversarial.StyleGenerator2`, :func:`~generativeaikit.adversarial.path_lengths`
     - :doc:`/api/gallery/adversarial/images/plot_25_stylegan2`
   * - Train on few images
     - :func:`~generativeaikit.adversarial.diff_augment`, :class:`~generativeaikit.adversarial.AdaptiveAugment`
     - :doc:`/api/gallery/adversarial/images/plot_26_differentiable_augmentation`

Everything else: :doc:`API reference </api/adversarial>` · :doc:`examples </api/gallery/adversarial/index>` · :doc:`exercises </exercises/adversarial>`.

generativeaikit.flows
---------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Fit a flow by maximum likelihood
     - :func:`~generativeaikit.flows.fit_flow`, :func:`~generativeaikit.flows.coupling_stack`
     - :doc:`/api/gallery/flows/foundations/plot_05_realnvp`
   * - Evaluate a density or draw samples
     - :func:`~generativeaikit.flows.log_prob`, :func:`~generativeaikit.flows.sample`
     - :doc:`/api/gallery/flows/foundations/plot_05_realnvp`
   * - Build an autoregressive flow
     - :class:`~generativeaikit.flows.MAF`, :class:`~generativeaikit.flows.IAF`, :class:`~generativeaikit.flows.MADE`
     - :doc:`/api/gallery/flows/autoregressive/plot_07_maf`
   * - Use a continuous-time flow
     - :class:`~generativeaikit.flows.CNF`, :func:`~generativeaikit.flows.integrate`
     - :doc:`/api/gallery/flows/continuous/plot_09_neural_ode`
   * - Train by flow matching
     - :func:`~generativeaikit.flows.fit_matching`, :func:`~generativeaikit.flows.matching_targets`
     - :doc:`/api/gallery/flows/matching/plot_14_flow_matching`
   * - Straighten the paths
     - :func:`~generativeaikit.flows.reflow_pairs`, :func:`~generativeaikit.flows.steps_report`
     - :doc:`/api/gallery/flows/matching/plot_15_rectified_flow`
   * - Sample a physical energy
     - :func:`~generativeaikit.flows.fit_boltzmann`, :func:`~generativeaikit.flows.reweight`
     - :doc:`/api/gallery/flows/variational/plot_13_boltzmann_generators`
   * - Check a log-determinant by brute force
     - :func:`~generativeaikit.flows.brute_force_log_det`
     - :doc:`/api/gallery/flows/continuous/plot_11_iresnet`
   * - Model a density with sharp, separate modes in one layer
     - :class:`~generativeaikit.flows.NAF`
     - :doc:`/api/gallery/flows/autoregressive/plot_19_naf`
   * - Fit a density to integer data
     - :func:`~generativeaikit.flows.fit_dequantized`, :func:`~generativeaikit.flows.discrete_log_prob`
     - :doc:`/api/gallery/flows/foundations/plot_21_dequantization`
   * - Test whether inputs look like the training data
     - :func:`~generativeaikit.flows.typicality_scores`
     - :doc:`/api/gallery/flows/foundations/plot_20_ood_likelihood`
   * - Fit an input-output map with an ODE
     - :class:`~generativeaikit.flows.AugmentedODE`, :func:`~generativeaikit.flows.fit_ode_map`
     - :doc:`/api/gallery/flows/continuous/plot_22_augmented_ode`
   * - Train an invertible ResNet without bias
     - :class:`~generativeaikit.flows.ResidualFlow`, :func:`~generativeaikit.flows.russian_roulette_log_det`
     - :doc:`/api/gallery/flows/continuous/plot_23_residual_flows`
   * - Model angles or directions
     - :class:`~generativeaikit.flows.TorusFlow`, :func:`~generativeaikit.flows.fit_sphere_matching`
     - :doc:`/api/gallery/flows/matching/plot_24_tori_spheres`
   * - Model identical particles
     - :class:`~generativeaikit.flows.EquivariantFlow`, :func:`~generativeaikit.flows.centred_log_prob`
     - :doc:`/api/gallery/flows/continuous/plot_25_equivariant_flows`

Everything else: :doc:`API reference </api/flows>` · :doc:`examples </api/gallery/flows/index>` · :doc:`exercises </exercises/flows>`.

generativeaikit.diffusion
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Choose a noise schedule
     - :func:`~generativeaikit.diffusion.linear_schedule`, :func:`~generativeaikit.diffusion.cosine_schedule`
     - :doc:`/api/gallery/diffusion/sampling/plot_04_sohl_dickstein`
   * - Train a denoiser
     - :func:`~generativeaikit.diffusion.ddpm_loss`
     - :doc:`/api/gallery/diffusion/sampling/plot_06_ddpm`
   * - Sample step by step
     - :func:`~generativeaikit.diffusion.ddpm_sample`
     - :doc:`/api/gallery/diffusion/sampling/plot_06_ddpm`
   * - Sample in fewer steps
     - :func:`~generativeaikit.diffusion.ddim_sample`, :func:`~generativeaikit.diffusion.consistency_sample`
     - :doc:`/api/gallery/diffusion/sampling/plot_07_ddim`
   * - Sample with a high-order solver
     - :func:`~generativeaikit.diffusion.dpm_solver_sample`, :func:`~generativeaikit.diffusion.dpm_solver_pp_sample`
     - :doc:`/api/gallery/diffusion/fast/plot_21_dpm_solver`
   * - Distill to one step
     - :func:`~generativeaikit.diffusion.dmd_gradient`, :func:`~generativeaikit.diffusion.dmd_loss`
     - :doc:`/api/gallery/diffusion/fast/plot_26_dmd`
   * - Learn the score
     - :func:`~generativeaikit.diffusion.dsm_loss`, :func:`~generativeaikit.diffusion.annealed_langevin`
     - :doc:`/api/gallery/diffusion/score/plot_05_ncsn`
   * - Denoise with a score
     - :func:`~generativeaikit.diffusion.tweedie`
     - :doc:`/api/gallery/diffusion/score/plot_20_tweedie`
   * - Sample with the SDE or the ODE
     - :func:`~generativeaikit.diffusion.reverse_sde_sample`, :func:`~generativeaikit.diffusion.probability_flow_sample`
     - :doc:`/api/gallery/diffusion/sampling/plot_08_score_sde`
   * - Steer samples towards a class
     - :func:`~generativeaikit.diffusion.cfg_eps`, :func:`~generativeaikit.diffusion.classifier_guided_eps`
     - :doc:`/api/gallery/diffusion/guidance/plot_13_cfg`
   * - Edit, fill in or reconstruct data
     - :func:`~generativeaikit.diffusion.sdedit`, :func:`~generativeaikit.diffusion.repaint_sample`, :func:`~generativeaikit.diffusion.dps_sample`
     - :doc:`/api/gallery/diffusion/guidance/plot_22_inverse_problems`
   * - Add a condition to a trained model
     - :class:`~generativeaikit.diffusion.ControlNet`
     - :doc:`/api/gallery/diffusion/guidance/plot_25_controlnet`
   * - Bound the likelihood
     - :func:`~generativeaikit.diffusion.vdm_bound`, :func:`~generativeaikit.diffusion.vdm_loss`
     - :doc:`/api/gallery/diffusion/sampling/plot_23_vdm`
   * - Get the exact score to compare with
     - :func:`~generativeaikit.diffusion.mixture_score`
     - :doc:`/api/gallery/diffusion/sampling/plot_08_score_sde`
   * - Diffuse over tokens
     - :func:`~generativeaikit.diffusion.d3pm_sample`, :func:`~generativeaikit.diffusion.llada_sample`
     - :doc:`/api/gallery/diffusion/text/plot_11_d3pm`
   * - Sample masked text exactly
     - :func:`~generativeaikit.diffusion.mdlm_sample`, :func:`~generativeaikit.diffusion.exact_logits`
     - :doc:`/api/gallery/diffusion/text/plot_24_masked_text_diffusion`
   * - Compare samples with data
     - :func:`~generativeaikit.diffusion.mmd`
     - :doc:`/api/gallery/diffusion/score/plot_01_anderson`

Everything else: :doc:`API reference </api/diffusion>` · :doc:`examples </api/gallery/diffusion/index>` · :doc:`exercises </exercises/diffusion>`.

generativeaikit.multimodal
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - To
     - Use
     - Example
   * - Match images and captions
     - :class:`~generativeaikit.multimodal.DualEncoder`, :func:`~generativeaikit.multimodal.train_dual_encoder`, :func:`~generativeaikit.multimodal.retrieval_accuracy`
     - :doc:`/api/gallery/multimodal/alignment/plot_10_clip`
   * - Classify images with a Transformer
     - :class:`~generativeaikit.multimodal.ViT`, :func:`~generativeaikit.multimodal.train_vit`
     - :doc:`/api/gallery/multimodal/conditioning/plot_09_vit`
   * - Caption an image
     - :class:`~generativeaikit.multimodal.ShowAndTell`, :class:`~generativeaikit.multimodal.ShowAttendTell`, :func:`~generativeaikit.multimodal.train_captioner`
     - :doc:`/api/gallery/multimodal/captioning/plot_03_show_and_tell`
   * - Connect images to a language model
     - :class:`~generativeaikit.multimodal.LLaVA`, :class:`~generativeaikit.multimodal.Flamingo`, :class:`~generativeaikit.multimodal.BLIP2`, :func:`~generativeaikit.multimodal.train_bridge`
     - :doc:`/api/gallery/multimodal/bridges/plot_15_llava`
   * - Answer questions about an image
     - :class:`~generativeaikit.multimodal.FiLMNet`, :func:`~generativeaikit.multimodal.train_vqa`
     - :doc:`/api/gallery/multimodal/conditioning/plot_08_film`
   * - Generate images from text
     - :class:`~generativeaikit.multimodal.TextGAN`, :func:`~generativeaikit.multimodal.train_text_gan`
     - :doc:`/api/gallery/multimodal/generation/plot_07_gan_cls`
   * - Model pixels or audio samples in order
     - :class:`~generativeaikit.multimodal.PixelCNN`, :class:`~generativeaikit.multimodal.WaveNet`
     - :doc:`/api/gallery/multimodal/generation/plot_06_pixelcnn`
   * - Encode audio as tokens
     - :func:`~generativeaikit.multimodal.fit_rvq`, :func:`~generativeaikit.multimodal.rvq_encode`, :func:`~generativeaikit.multimodal.mu_law_encode`
     - :doc:`/api/gallery/multimodal/audio/plot_12_soundstream`
   * - Find what two data sets share
     - :func:`~generativeaikit.multimodal.cca`, :func:`~generativeaikit.multimodal.cca_retrieval`
     - :doc:`/api/gallery/multimodal/alignment/plot_18_cca`
   * - Measure the gap between two sets of embeddings
     - :func:`~generativeaikit.multimodal.modality_gap`, :func:`~generativeaikit.multimodal.shift_along_gap`
     - :doc:`/api/gallery/multimodal/alignment/plot_23_modality_gap`
   * - Transcribe sound without aligned labels
     - :class:`~generativeaikit.multimodal.CTCNet`, :func:`~generativeaikit.multimodal.ctc_loss`, :func:`~generativeaikit.multimodal.transcribe`
     - :doc:`/api/gallery/multimodal/audio/plot_19_ctc`
   * - Learn from unlabelled audio
     - :class:`~generativeaikit.multimodal.Wav2Vec`, :func:`~generativeaikit.multimodal.pretrain_wav2vec`, :func:`~generativeaikit.multimodal.readout_error`
     - :doc:`/api/gallery/multimodal/audio/plot_21_wav2vec`
   * - Check whether a model looks at the image
     - :func:`~generativeaikit.multimodal.ask_open_questions`, :func:`~generativeaikit.multimodal.open_vqa_accuracy`
     - :doc:`/api/gallery/multimodal/conditioning/plot_20_vqa`
   * - Read images and sound with one network
     - :class:`~generativeaikit.multimodal.Perceiver`, :func:`~generativeaikit.multimodal.image_elements`, :func:`~generativeaikit.multimodal.audio_elements`
     - :doc:`/api/gallery/multimodal/conditioning/plot_22_perceiver`
   * - Count objects a model invents
     - :func:`~generativeaikit.multimodal.pope_questions`, :func:`~generativeaikit.multimodal.poll_scores`
     - :doc:`/api/gallery/multimodal/bridges/plot_24_pope`

Everything else: :doc:`API reference </api/multimodal>` · :doc:`examples </api/gallery/multimodal/index>` · :doc:`exercises </exercises/multimodal>`.
