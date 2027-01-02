"""Sphinx configuration for generativeaikit."""

import os
import re
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

import gallery_cache  # noqa: E402  (docs/gallery_cache.py)


def _release():
    """Installed distribution version, falling back to generativeaikit/__init__.py.

    The metadata lookup only succeeds when generativeaikit is installed, so a docs
    build from a fresh clone would otherwise die with PackageNotFoundError.
    """
    try:
        return _dist_version("generativeaikit")
    except PackageNotFoundError:
        init = Path(__file__).resolve().parents[2] / "generativeaikit" / "__init__.py"
        return re.search(r'^__version__\s*=\s*"([^"]+)"', init.read_text(), re.M).group(1)


project = "generativeaikit"
author = "Charles Poli"
copyright = "2026, Charles Poli"
release = _release()
del _release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # NumPy-style docstrings
    "sphinx.ext.mathjax",
    "sphinx.ext.doctest",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "myst_parser",
    "sphinx_gallery.gen_gallery",
    "sphinx_design",
    "sphinx_sitemap",
    "sphinxext.opengraph",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "api/gallery/**/*.ipynb"]

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_ivar = True
napoleon_preprocess_types = True
# An attribute without a type in its docstring stays untyped: napoleon would paste the raw
# annotation, such as tuple[str, ...], which does not resolve as a link.
napoleon_attr_annotations = False
napoleon_type_aliases = {
    "array_like": ":term:`numpy:array_like`",
    "callable": "collections.abc.Callable",
    "dtype": "numpy.dtype",
    "iterable": "collections.abc.Iterable",
    "mapping": "collections.abc.Mapping",
    "ndarray": "numpy.ndarray",
    "sequence": "collections.abc.Sequence",
    "Critic": "generativeaikit.adversarial.systems.networks.Critic",
    "DomainAdaptation": "generativeaikit.adversarial.core.base.DomainAdaptation",
    "ImitationResult": "generativeaikit.adversarial.core.base.ImitationResult",
    "InfoGANResult": "generativeaikit.adversarial.core.base.InfoGANResult",
    "BiGANResult": "generativeaikit.adversarial.core.base.BiGANResult",
    "ParallelLines": "generativeaikit.adversarial.core.base.ParallelLines",
    "StyleGenerator": "generativeaikit.adversarial.systems.stylegan.StyleGenerator",
    "HuffmanTree": "generativeaikit.tokens.systems.output_layers.HuffmanTree",
    "OutputLayerFit": "generativeaikit.tokens.systems.output_layers.OutputLayerFit",
    "BiLM": "generativeaikit.tokens.systems.contextual.BiLM",
    "TyingRun": "generativeaikit.tokens.systems.tying.TyingRun",
    "TensorParallelResult": "generativeaikit.pretraining.systems.parallel.TensorParallelResult",
    "PermutationLM": "generativeaikit.pretraining.systems.permutation.PermutationLM",
    "WeightAverage": "generativeaikit.pretraining.systems.averaging.WeightAverage",
    "CollapseRun": "generativeaikit.pretraining.systems.collapse.CollapseRun",
    "DataPolicy": "generativeaikit.pretraining.systems.collapse.DataPolicy",
    "BootstrapComparison": "generativeaikit.evaluation.core.base.BootstrapComparison",
    "BrierDecomposition": "generativeaikit.evaluation.core.base.BrierDecomposition",
    "GuessingBounds": "generativeaikit.evaluation.core.base.GuessingBounds",
    "KappaResult": "generativeaikit.evaluation.core.base.KappaResult",
    "LengthControlFit": "generativeaikit.evaluation.core.base.LengthControlFit",
    "LengthStudy": "generativeaikit.evaluation.core.base.LengthStudy",
    "NaiveBayesClassifier": "generativeaikit.evaluation.core.base.NaiveBayesClassifier",
    "NLIDataset": "generativeaikit.evaluation.core.base.NLIDataset",
    "PrecisionRecallCurve": "generativeaikit.evaluation.core.base.PrecisionRecallCurve",
    "Tensor": "generativeaikit.neural.core.tensor.Tensor",
    "DiscreteDiffusion": "generativeaikit.diffusion.core.base.DiscreteDiffusion",
    "GaussianMixture": "generativeaikit.diffusion.core.base.GaussianMixture",
    "Module": "generativeaikit.neural.systems.module.Module",
    "NoiseSchedule": "generativeaikit.diffusion.core.base.NoiseSchedule",
    "Preconditioning": "generativeaikit.diffusion.core.base.Preconditioning",
    "Samples": "generativeaikit.diffusion.core.base.Samples",
    "ScoreMLP": "generativeaikit.diffusion.systems.networks.ScoreMLP",
    "ScoreMatchingFit": "generativeaikit.diffusion.core.base.ScoreMatchingFit",
    "TextVAE": "generativeaikit.diffusion.systems.networks.TextVAE",
    "VariationalBound": "generativeaikit.diffusion.core.base.VariationalBound",
    "VESDE": "generativeaikit.diffusion.core.base.VESDE",
    "VPSDE": "generativeaikit.diffusion.core.base.VPSDE",
    "ActivationCache": "generativeaikit.interpretability.core.base.ActivationCache",
    "AdversarialAttention": "generativeaikit.interpretability.core.base.AdversarialAttention",
    "AttentionClassifier": "generativeaikit.interpretability.systems.attention.AttentionClassifier",
    "AttributeScores": "generativeaikit.multimodal.core.base.AttributeScores",
    "AttributionGraph": "generativeaikit.interpretability.core.base.AttributionGraph",
    "BertScore": "generativeaikit.evaluation.core.base.BertScore",
    "BleuScore": "generativeaikit.evaluation.core.base.BleuScore",
    "Blobs": "generativeaikit.multimodal.core.base.Blobs",
    "BootstrapIntervals": "generativeaikit.evaluation.core.base.BootstrapIntervals",
    "BradleyTerryFit": "generativeaikit.evaluation.core.base.BradleyTerryFit",
    "CaptionBridge": "generativeaikit.multimodal.systems.bridges.CaptionBridge",
    "CausalTrace": "generativeaikit.interpretability.core.base.CausalTrace",
    "CCAResult": "generativeaikit.multimodal.core.base.CCAResult",
    "CharNGramModel": "generativeaikit.evaluation.core.base.CharNGramModel",
    "CharTokenizer": "generativeaikit.datasets.text.CharTokenizer",
    "ChunkIndex": "generativeaikit.tools.core.base.ChunkIndex",
    "ClozeQuestions": "generativeaikit.evaluation.core.base.ClozeQuestions",
    "ColBERT": "generativeaikit.tools.systems.dense.ColBERT",
    "Company": "generativeaikit.tools.systems.environments.Company",
    "CompanyQuestion": "generativeaikit.tools.core.base.CompanyQuestion",
    "Corpus": "generativeaikit.tools.core.base.Corpus",
    "CrossEncoder": "generativeaikit.tools.systems.cross_encoder.CrossEncoder",
    "CTCNet": "generativeaikit.multimodal.systems.ctc.CTCNet",
    "Datastore": "generativeaikit.tools.core.base.Datastore",
    "DebateResult": "generativeaikit.tools.core.base.DebateResult",
    "DeViSE": "generativeaikit.multimodal.systems.contrastive.DeViSE",
    "DictionaryStats": "generativeaikit.interpretability.core.base.DictionaryStats",
    "DiffusionResult": "generativeaikit.tools.core.base.DiffusionResult",
    "DualEncoder": "generativeaikit.tools.systems.dense.DualEncoder",
    "EditAlignment": "generativeaikit.evaluation.core.base.EditAlignment",
    "EloRatings": "generativeaikit.evaluation.core.base.EloRatings",
    "ErrorRate": "generativeaikit.evaluation.core.base.ErrorRate",
    "FactTask": "generativeaikit.interpretability.systems.tasks.FactTask",
    "FeatureSet": "generativeaikit.evaluation.core.base.FeatureSet",
    "FeedbackTask": "generativeaikit.tools.core.base.FeedbackTask",
    "FiLMNet": "generativeaikit.multimodal.systems.film.FiLMNet",
    "GridWorld": "generativeaikit.tools.systems.environments.GridWorld",
    "FeatureVisualization": "generativeaikit.interpretability.core.base.FeatureVisualization",
    "GrokRun": "generativeaikit.interpretability.core.base.GrokRun",
    "HeadAttention": "generativeaikit.interpretability.systems.transformer.HeadAttention",
    "Histograms": "generativeaikit.evaluation.core.base.Histograms",
    "HNSW": "generativeaikit.tools.systems.ann.HNSW",
    "HookedTransformer": "generativeaikit.interpretability.systems.transformer.HookedTransformer",
    "HyperplaneLSH": "generativeaikit.tools.systems.ann.HyperplaneLSH",
    "ImageText": "generativeaikit.multimodal.core.base.ImageText",
    "InceptionScore": "generativeaikit.evaluation.core.base.InceptionScore",
    "InjectionOutcome": "generativeaikit.tools.core.base.InjectionOutcome",
    "InjectionTask": "generativeaikit.tools.core.base.InjectionTask",
    "InterpolationCurve": "generativeaikit.tools.core.base.InterpolationCurve",
    "InvertedIndex": "generativeaikit.tools.systems.sparse.InvertedIndex",
    "IOIPrompts": "generativeaikit.interpretability.systems.tasks.IOIPrompts",
    "IRTData": "generativeaikit.evaluation.core.base.IRTData",
    "IRTFit": "generativeaikit.evaluation.core.base.IRTFit",
    "JudgeStudy": "generativeaikit.evaluation.core.base.JudgeStudy",
    "Lexicon": "generativeaikit.multimodal.core.base.Lexicon",
    "LSTMCopier": "generativeaikit.tools.systems.ntm.LSTMCopier",
    "MauveResult": "generativeaikit.evaluation.core.base.MauveResult",
    "MemN2N": "generativeaikit.tools.systems.memnet.MemN2N",
    "MemoryRecord": "generativeaikit.tools.core.base.MemoryRecord",
    "MixedModal": "generativeaikit.multimodal.systems.tokenized.MixedModal",
    "ModularMLP": "generativeaikit.interpretability.systems.grokking.ModularMLP",
    "MultipleChoiceResult": "generativeaikit.evaluation.core.base.MultipleChoiceResult",
    "NeuralTuringMachine": "generativeaikit.tools.systems.ntm.NeuralTuringMachine",
    "NTMTrace": "generativeaikit.tools.core.base.NTMTrace",
    "ObjectPoller": "generativeaikit.multimodal.systems.hallucination.ObjectPoller",
    "OpenQuestions": "generativeaikit.multimodal.core.base.OpenQuestions",
    "OthelloTask": "generativeaikit.interpretability.systems.tasks.OthelloTask",
    "PageRankResult": "generativeaikit.tools.core.base.PageRankResult",
    "PairwiseVotes": "generativeaikit.evaluation.core.base.PairwiseVotes",
    "ParametricMemory": "generativeaikit.tools.systems.agents.ParametricMemory",
    "PassAtKStudy": "generativeaikit.evaluation.core.base.PassAtKStudy",
    "PatchingResult": "generativeaikit.interpretability.core.base.PatchingResult",
    "Perceiver": "generativeaikit.multimodal.systems.perceiver.Perceiver",
    "PixelCNN": "generativeaikit.multimodal.systems.pixelcnn.PixelCNN",
    "PollScores": "generativeaikit.multimodal.core.base.PollScores",
    "PositionBiasFit": "generativeaikit.evaluation.core.base.PositionBiasFit",
    "PositionCurve": "generativeaikit.tools.core.base.PositionCurve",
    "PRDCurve": "generativeaikit.evaluation.core.base.PRDCurve",
    "Probe": "generativeaikit.interpretability.core.base.Probe",
    "ProductQuantizer": "generativeaikit.tools.systems.ann.ProductQuantizer",
    "QueryPassagePairs": "generativeaikit.tools.core.base.QueryPassagePairs",
    "Questions": "generativeaikit.multimodal.core.base.Questions",
    "RandomProjection": "generativeaikit.evaluation.core.base.RandomProjection",
    "RankingMetrics": "generativeaikit.tools.core.base.RankingMetrics",
    "RealmModel": "generativeaikit.tools.systems.realm.RealmModel",
    "RecallTask": "generativeaikit.datasets.recall.RecallTask",
    "ReflexionResult": "generativeaikit.tools.core.base.ReflexionResult",
    "ReliabilityDiagram": "generativeaikit.evaluation.core.base.ReliabilityDiagram",
    "RerankTask": "generativeaikit.tools.core.base.RerankTask",
    "ResidualCodebooks": "generativeaikit.multimodal.core.base.ResidualCodebooks",
    "RougeScore": "generativeaikit.evaluation.core.base.RougeScore",
    "Scenes": "generativeaikit.multimodal.core.base.Scenes",
    "SearchResult": "generativeaikit.tools.core.base.SearchResult",
    "Selectivity": "generativeaikit.interpretability.core.base.Selectivity",
    "ShapeCNN": "generativeaikit.interpretability.systems.gradcam.ShapeCNN",
    "ShapleyValues": "generativeaikit.interpretability.core.base.ShapleyValues",
    "ShowAndTell": "generativeaikit.multimodal.systems.captioning.ShowAndTell",
    "ShowAttendTell": "generativeaikit.multimodal.systems.captioning.ShowAttendTell",
    "SparseDictionary": "generativeaikit.interpretability.systems.dictionaries.SparseDictionary",
    "StoryTask": "generativeaikit.tools.core.base.StoryTask",
    "SurrogateFit": "generativeaikit.interpretability.core.base.SurrogateFit",
    "SyntheticLogits": "generativeaikit.evaluation.core.base.SyntheticLogits",
    "TCAVResult": "generativeaikit.interpretability.core.base.TCAVResult",
    "TemperatureScaling": "generativeaikit.evaluation.core.base.TemperatureScaling",
    "TextGAN": "generativeaikit.multimodal.systems.gan_cls.TextGAN",
    "TinyBenchmarkEstimate": "generativeaikit.evaluation.core.base.TinyBenchmarkEstimate",
    "TinyGPT": "generativeaikit.neural.systems.gpt.TinyGPT",
    "ToneSpeech": "generativeaikit.multimodal.core.base.ToneSpeech",
    "ToolBox": "generativeaikit.tools.systems.environments.ToolBox",
    "ToolCallFilter": "generativeaikit.tools.core.base.ToolCallFilter",
    "ToyModel": "generativeaikit.interpretability.systems.superposition.ToyModel",
    "TrainResult": "generativeaikit.neural.core.base.TrainResult",
    "Trajectory": "generativeaikit.tools.core.base.Trajectory",
    "TunedLens": "generativeaikit.interpretability.core.base.TunedLens",
    "ViT": "generativeaikit.multimodal.systems.vit.ViT",
    "VQANet": "generativeaikit.multimodal.systems.vqa.VQANet",
    "VQVAE": "generativeaikit.autoencoders.systems.vq.VQVAE",
    "Wav2Vec": "generativeaikit.multimodal.systems.wav2vec.Wav2Vec",
    "WaveNet": "generativeaikit.multimodal.systems.wavenet.WaveNet",
    "WebGraph": "generativeaikit.tools.core.base.WebGraph",
    "WordEmbeddings": "generativeaikit.evaluation.core.base.WordEmbeddings",
    "WordProblem": "generativeaikit.tools.core.base.WordProblem",
    "Autoencoder": "generativeaikit.autoencoders.systems.autoencoder.Autoencoder",
    "AutoencoderTraining": "generativeaikit.autoencoders.core.base.AutoencoderTraining",
    "BarsDistribution": "generativeaikit.autoencoders.core.base.BarsDistribution",
    "BoltzmannMachine": "generativeaikit.autoencoders.core.base.BoltzmannMachine",
    "BoltzmannTraining": "generativeaikit.autoencoders.core.base.BoltzmannTraining",
    "ConditionalVAE": "generativeaikit.autoencoders.systems.conditional_vae.ConditionalVAE",
    "ConditionalVAETraining": "generativeaikit.autoencoders.core.base.ConditionalVAETraining",
    "DBN": "generativeaikit.autoencoders.core.base.DBN",
    "DBNTraining": "generativeaikit.autoencoders.core.base.DBNTraining",
    "HelmholtzMachine": "generativeaikit.autoencoders.core.base.HelmholtzMachine",
    "HelmholtzTraining": "generativeaikit.autoencoders.core.base.HelmholtzTraining",
    "HierarchicalVQVAE": "generativeaikit.autoencoders.systems.vq.HierarchicalVQVAE",
    "LadderTraining": "generativeaikit.autoencoders.core.base.LadderTraining",
    "LadderVAE": "generativeaikit.autoencoders.systems.ladder.LadderVAE",
    "MAE": "generativeaikit.autoencoders.systems.mae.MAE",
    "MAETraining": "generativeaikit.autoencoders.core.base.MAETraining",
    "PPCA": "generativeaikit.autoencoders.core.base.PPCA",
    "PriorTraining": "generativeaikit.autoencoders.core.base.PriorTraining",
    "RBM": "generativeaikit.autoencoders.core.base.RBM",
    "RBMGradient": "generativeaikit.autoencoders.core.base.RBMGradient",
    "RBMTraining": "generativeaikit.autoencoders.core.base.RBMTraining",
    "SparseCoding": "generativeaikit.autoencoders.core.base.SparseCoding",
    "SpriteImages": "generativeaikit.autoencoders.core.base.SpriteImages",
    "TopicSentences": "generativeaikit.autoencoders.core.base.TopicSentences",
    "VAE": "generativeaikit.autoencoders.systems.vae.VAE",
    "VAETraining": "generativeaikit.autoencoders.core.base.VAETraining",
    "VQTraining": "generativeaikit.autoencoders.core.base.VQTraining",
    "WAETraining": "generativeaikit.autoencoders.core.base.WAETraining",
    "BeamSearchResult": "generativeaikit.decoding.core.base.BeamSearchResult",
    "ChiSquareTest": "generativeaikit.decoding.core.base.ChiSquareTest",
    "FSM": "generativeaikit.decoding.core.base.FSM",
    "Generation": "generativeaikit.decoding.core.base.Generation",
    "HMM": "generativeaikit.decoding.core.base.HMM",
    "HMMPosterior": "generativeaikit.decoding.core.base.HMMPosterior",
    "HMMSample": "generativeaikit.decoding.core.base.HMMSample",
    "MBRResult": "generativeaikit.decoding.core.base.MBRResult",
    "ParallelDecodeResult": "generativeaikit.decoding.core.base.ParallelDecodeResult",
    "SpeculativeResult": "generativeaikit.decoding.core.base.SpeculativeResult",
    "TokenIndex": "generativeaikit.decoding.core.base.TokenIndex",
    "ViterbiPath": "generativeaikit.decoding.core.base.ViterbiPath",
    "WatermarkDetection": "generativeaikit.decoding.core.base.WatermarkDetection",
    "WatermarkPValue": "generativeaikit.decoding.core.base.WatermarkPValue",
    "EagleHead": "generativeaikit.decoding.systems.lookahead.EagleHead",
    "GPTLM": "generativeaikit.decoding.systems.models.GPTLM",
    "MarkovLM": "generativeaikit.decoding.systems.models.MarkovLM",
    "NGramLM": "generativeaikit.decoding.systems.models.NGramLM",
    "TopicLM": "generativeaikit.decoding.systems.models.TopicLM",
    "LookaheadTable": "generativeaikit.decoding.systems.parallel.LookaheadTable",
    "MedusaHeads": "generativeaikit.decoding.systems.parallel.MedusaHeads",
}

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_typehints = "description"
autodoc_member_order = "bysource"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# Every cross-reference must resolve: a broken link is a build error.
nitpicky = True
# sphinx_gallery_conf holds a function-free dict, but keep the cache warning quiet.
suppress_warnings = ["config.cache"]
# Types that no inventory documents as a class, so a link to them cannot resolve.
nitpick_ignore: list[tuple[str, str]] = [
    # NumPy's typing aliases and scalar types, as autodoc expands them from annotations.
    ("py:class", "numpy._typing._array_like.ArrayLike"),
    ("py:class", "numpy._typing._array_like.NDArray"),
    ("py:class", "numpy._typing._array.NDArray"),  # NumPy 2.6 and later
    ("py:class", "numpy._typing._dtype_like.DTypeLike"),
    ("py:class", "numpy.complex128"),
    ("py:class", "numpy.float64"),
    ("py:class", "numpy.int64"),
    ("py:class", "numpy.int8"),
    ("py:func", "numpy.add.at"),
    # The kit's own type aliases and constants.
    ("py:class", "ArrayLike"),
    ("py:class", "IntArray"),
    ("py:class", "Parametrization"),
    ("py:class", "Rng"),
    ("py:data", "generativeaikit.constants.DEFAULT_DTYPE"),
    # Private base classes, shown by "Bases:".
    ("py:class", "generativeaikit.flows.systems.autoregressive._Autoregressive"),
    ("py:class", "generativeaikit.flows.systems.coupling._Coupling"),
    ("py:class", "generativeaikit.multimodal.systems.captioning._Captioner"),
    ("py:class", "generativeaikit.neural.core.tensor._GradMode"),
    # Type variables.
    ("py:class", "generativeaikit.efficiency.utils.lm.M"),
    ("py:class", "generativeaikit.multimodal.utils.lm.M"),
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# Single source of truth for the subpackages, in PLAN.md D9 order. Every card
# grid (homepage, api, examples, history, exercises and the per-subpackage hub
# pages) and the cross-link strip atop each domain page is generated from this
# table by _generate_subpackage_docs() below. A domain session edits only its
# own row (summary, hero), never the order.
SUBPACKAGES = [
    {
        "name": "neural",
        "category": "Foundations",
        "title": "Neural networks",
        "summary": "Tape-based autodiff, layers, optimizers, a seeded training loop and a "
        "reference TinyGPT: the engine every other domain trains with.",
        "hero": "_static/images/readme_neural.png",
    },
    {
        "name": "ngrams",
        "category": "Foundations",
        "title": "N-gram language models",
        "summary": "Markov chains of letters and words, smoothing and back-off, perplexity, "
        "and the count-based models that came before neural ones.",
        "hero": "_static/images/readme_ngrams.png",
    },
    {
        "name": "tokens",
        "category": "Foundations",
        "title": "Tokenization",
        "summary": "Characters, words, byte-pair encoding, WordPiece and unigram tokenizers, "
        "and word embeddings learned from co-occurrence.",
        "hero": "_static/images/readme_tokens.png",
    },
    {
        "name": "attention",
        "category": "Architectures",
        "title": "Attention and transformers",
        "summary": "Additive and dot-product attention, multi-head self-attention, positional "
        "encodings and the transformer block, built up piece by piece.",
        "hero": "_static/images/readme_attention.png",
    },
    {
        "name": "recurrent",
        "category": "Architectures",
        "title": "Recurrent networks",
        "summary": "Elman networks, backpropagation through time, vanishing gradients, LSTMs, "
        "GRUs, sequence-to-sequence models and state-space layers.",
        "hero": "_static/images/readme_recurrent.png",
    },
    {
        "name": "autoencoders",
        "category": "Generative models",
        "title": "Autoencoders",
        "summary": "Linear and deep autoencoders, variational autoencoders and the "
        "reparameterization trick, and discrete latent codes.",
        "hero": "_static/images/readme_autoencoders.png",
    },
    {
        "name": "adversarial",
        "category": "Generative models",
        "title": "Adversarial networks",
        "summary": "Generative adversarial networks on toy distributions, mode collapse, "
        "Wasserstein critics and conditional generators.",
        "hero": "_static/images/readme_adversarial.png",
    },
    {
        "name": "flows",
        "category": "Generative models",
        "title": "Normalizing flows",
        "summary": "Change of variables, coupling and autoregressive flows, exact likelihoods, "
        "and continuous flows trained by flow matching.",
        "hero": "_static/images/readme_flows.png",
    },
    {
        "name": "diffusion",
        "category": "Generative models",
        "title": "Diffusion models",
        "summary": "Score matching, DDPM, DDIM and SDE samplers, guidance, fast samplers, "
        "latent diffusion and DiT on exact 2D scores and shapes, and diffusion LMs on Dyck.",
        "hero": "_static/images/readme_diffusion.png",
    },
    {
        "name": "multimodal",
        "category": "Generative models",
        "title": "Multimodal models",
        "summary": "Contrastive image-text pairs, captioning, vision transformers on patches, "
        "and text-conditioned generation of synthetic shapes.",
        "hero": "_static/images/readme_multimodal.png",
    },
    {
        "name": "pretraining",
        "category": "Training",
        "title": "Pretraining",
        "summary": "Next-token and masked objectives, learning-rate schedules, data mixtures "
        "and the training curves of tiny language models.",
        "hero": "_static/images/readme_pretraining.png",
    },
    {
        "name": "scaling",
        "category": "Training",
        "title": "Scaling laws",
        "summary": "Power laws in parameters, data and compute, compute-optimal allocation, "
        "and the curves fitted from sweeps of tiny models.",
        "hero": "_static/images/readme_scaling.png",
    },
    {
        "name": "alignment",
        "category": "Training",
        "title": "Alignment",
        "summary": "Supervised fine-tuning, reward models from preferences, RLHF with policy "
        "gradients, direct preference optimization, and RL from verifiable rewards.",
        "hero": "_static/images/readme_alignment.png",
    },
    {
        "name": "decoding",
        "category": "Inference and use",
        "title": "Decoding",
        "summary": "Greedy and beam search, temperature, top-k and nucleus sampling, and "
        "constrained generation from a trained model.",
        "hero": "_static/images/readme_decoding.png",
    },
    {
        "name": "efficiency",
        "category": "Inference and use",
        "title": "Efficiency",
        "summary": "Pruning, quantization from int8 to ternary, distillation, mixtures of "
        "experts, LoRA, FlashAttention and KV-cache serving, measured on a tiny GPT.",
        "hero": "_static/images/readme_efficiency.png",
    },
    {
        "name": "reasoning",
        "category": "Inference and use",
        "title": "Reasoning",
        "summary": "Scratchpads and chain of thought, self-consistency, search over "
        "intermediate steps and verifiers, on synthetic arithmetic and puzzles.",
        "hero": "_static/images/readme_reasoning.png",
    },
    {
        "name": "tools",
        "category": "Inference and use",
        "title": "Tool use and agents",
        "summary": "Retrieval, simulated calculators, key-value stores and toy databases, and "
        "agent loops acting in a gridworld, all offline.",
        "hero": "_static/images/readme_tools.png",
    },
    {
        "name": "interpretability",
        "category": "Understanding",
        "title": "Interpretability",
        "summary": "Probes, attention patterns, induction heads, activation patching, "
        "superposition and sparse dictionaries in tiny transformers.",
        "hero": "_static/images/readme_interpretability.png",
    },
    {
        "name": "evaluation",
        "category": "Understanding",
        "title": "Evaluation",
        "summary": "Perplexity and calibration, benchmark construction, contamination, "
        "model-graded scoring and the statistics of comparing models.",
        "hero": "_static/images/readme_evaluation.png",
    },
]

for _s in SUBPACKAGES:
    _s["history_doc"] = f"{_s['name']}_breakthroughs"
    _s["examples_doc"] = f"api/gallery/{_s['name']}/index"
del _s

_CATEGORY_ORDER = [
    "Foundations",
    "Architectures",
    "Generative models",
    "Training",
    "Inference and use",
    "Understanding",
]
_GALLERY_SUBPACKAGES = [s["name"] for s in SUBPACKAGES]
# GENERATIVEAIKIT_GALLERY=<name> executes only that domain's examples; the others are
# still rendered (so every page and cross-reference resolves) but not run.
# Unset, every example runs (cached results are reused, see docs.yml).
_GALLERY_ONLY = os.environ.get("GENERATIVEAIKIT_GALLERY", "")
_GALLERY_PATTERN = rf"examples/{re.escape(_GALLERY_ONLY)}/.*plot_" if _GALLERY_ONLY else r"/plot_"

sphinx_gallery_conf = {
    "examples_dirs": [f"../../examples/{name}" for name in _GALLERY_SUBPACKAGES],
    "gallery_dirs": [f"api/gallery/{name}" for name in _GALLERY_SUBPACKAGES],
    "filename_pattern": _GALLERY_PATTERN,
    "download_all_examples": True,
    "within_subsection_order": "FileNameSortKey",
    "remove_config_comments": True,
    "abort_on_example_error": True,
    "image_scrapers": ("matplotlib",),
    # Records what each example runs, so that only a change to it reruns the example.
    "reset_modules": ("matplotlib", "seaborn", "gallery_cache.trace"),
    "reset_modules_order": "both",
    "capture_repr": (),
    # Lets ".. minigallery::" (used throughout docs/source/history/) resolve.
    "backreferences_dir": "gen_modules/backreferences",
    "doc_module": ("generativeaikit",),
    # Backreference files are named after the object, so names differing only in
    # case collide on case-insensitive file systems (macOS): datasets.SHAPES vs
    # datasets.shapes, and sphinx-gallery's guess that a method such as
    # flows.Scaling.log_det may also live at generativeaikit.Scaling.log_det vs the
    # generativeaikit.scaling module. The package root exports no classes, so its
    # CamelCase names are never real.
    "exclude_implicit_doc": {
        r"^generativeaikit\.datasets\.SHAPES$",
        r"^generativeaikit\.[A-Z]\w*[a-z]\w*(\.|$)",
    },
    # Run the examples in one worker process per core; GENERATIVEAIKIT_GALLERY_JOBS=1
    # runs them one at a time in the Sphinx process instead.
    "parallel": int(os.environ.get("GENERATIVEAIKIT_GALLERY_JOBS", os.cpu_count() or 1)),
}

doctest_global_setup = "import numpy as np\nimport generativeaikit"
# Docstring examples use their module's namespace and are tested by
# `pytest --doctest-modules`; `make doctest` runs only `.. doctest::` blocks.
doctest_test_doctest_blocks = ""

html_theme = "pydata_sphinx_theme"

# Search-engine metadata: sphinx-sitemap writes sitemap.xml with absolute
# URLs from html_baseurl, and sphinxext-opengraph adds a <meta
# name="description"> plus og:* link-preview tags from each page's text.
# html_baseurl also gives every page a <link rel="canonical">.
html_baseurl = "https://cpoli.github.io/generativeaikit/"
sitemap_url_scheme = "{link}"
sitemap_excludes = [
    # Listed as the bare site root instead; see _homepage_at_site_root.
    "index.html",
    "search.html",
    "genindex.html",
    "py-modindex.html",
    "*sg_execution_times.html",
    "_modules/*",
    # Include-only fragments (card grids, nav strips), not standalone pages.
    "_generated/grid_*",
    "_generated/vars.html",
    "_generated/nav/*",
]
ogp_site_url = html_baseurl
ogp_site_name = project
ogp_social_cards = {"enable": False}

# Page-view counts with GoatCounter (no cookies, no personal data). One
# site, cpoli.goatcounter.com, covers every cpoli.github.io project; the
# URL path tells the kits apart.
html_js_files = [
    (
        "https://gc.zgo.at/count.js",
        {"async": "async", "data-goatcounter": "https://cpoli.goatcounter.com/count"},
    ),
]
html_title = "generativeaikit"
html_theme_options = {
    "github_url": "https://github.com/cpoli/generativeaikit",
    "icon_links": [
        {
            "name": "Charles Poli",
            "url": "https://cpoli.github.io/",
            "icon": "fa-solid fa-user",
            "type": "fontawesome",
        },
    ],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
    "navigation_with_keys": True,
    "navigation_depth": 2,
    # The number of entries in index.rst's toctree, so that none falls into "More".
    "header_links_before_dropdown": 8,
}
html_static_path = ["_static"]
html_css_files = ["custom.css"]


def _card(link, summary, link_title):
    """One sphinx-design grid-item-card, indented for a ``.. grid::`` block."""
    return (
        f"   .. grid-item-card:: {link_title}\n"
        f"      :link: {link}\n"
        "      :link-type: doc\n\n"
        f"      {summary}\n\n"
    )


def _grid(cards):
    return ".. grid:: 1 2 3 3\n   :gutter: 2\n\n" + "".join(cards)


def _grouped_grid(link_fn):
    """A ``.. grid::`` per category, each preceded by a rubric heading."""
    parts = []
    for category in _CATEGORY_ORDER:
        members = [s for s in SUBPACKAGES if s["category"] == category]
        parts.append(f".. rubric:: {category}\n\n")
        parts.append(_grid([_card(link_fn(s), s["summary"], s["title"]) for s in members]))
        parts.append("\n")
    return "".join(parts)


def _write(path: Path, text: str):
    # An unchanged file keeps its modification time, or Sphinx rebuilds every page using it.
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _generate_subpackage_docs(app):
    """Generate the card grids, per-subpackage hub pages, and cross-link strips.

    Runs at "builder-inited", before Sphinx reads any source file that
    includes them. Everything lands under _generated/ (gitignored), since it
    is entirely derived from SUBPACKAGES.
    """
    out = Path(app.srcdir) / "_generated"
    # The release's own Zenodo DOI, so that the citation always matches CITATION.cff.
    cff = (Path(app.srcdir).parents[1] / "CITATION.cff").read_text()
    cite = {
        "cite_version": re.search(r'^version:\s*"?([^"\s]+)', cff, re.M).group(1),
        "cite_year": re.search(r'^date-released:\s*"?(\d{4})', cff, re.M).group(1),
        "cite_doi": re.search(r'^doi:\s*"?([^"\s]+)', cff, re.M).group(1),
    }
    _write(
        out / "vars.rst",
        f".. |num_subpackages| replace:: {len(SUBPACKAGES)}\n"
        + "".join(f".. |{name}| replace:: {value}\n" for name, value in cite.items()),
    )
    _write(out / "grid_api.rst", _grouped_grid(lambda s: f"/api/{s['name']}"))
    _write(out / "grid_examples.rst", _grouped_grid(lambda s: f"/{s['examples_doc']}"))
    _write(out / "grid_history.rst", _grouped_grid(lambda s: f"/history/{s['history_doc']}"))
    _write(out / "grid_exercises.rst", _grouped_grid(lambda s: f"/exercises/{s['name']}"))
    _write(out / "grid_hub.rst", _grouped_grid(lambda s: f"/_generated/subpackages/{s['name']}"))

    for s in SUBPACKAGES:
        name = s["name"]
        title = f"generativeaikit.{name}: {s['title']}"
        hero = (
            f".. image:: /{s['hero']}\n   :alt: Gallery figures for {s['title'].lower()}\n"
            "   :align: center\n\n"
            if s["hero"]
            else ""
        )
        cards = _grid(
            [
                _card(
                    f"/history/{s['history_doc']}",
                    "The breakthroughs behind this subpackage, linked to the implementation.",
                    "History",
                ),
                _card(f"/{s['examples_doc']}", "The runnable example gallery.", "Examples"),
                _card(f"/exercises/{name}", "Exercises with worked solutions.", "Exercises"),
                _card(f"/api/{name}", "Every public class and function.", "API reference"),
            ]
        )
        _write(
            out / "subpackages" / f"{name}.rst",
            f"{title}\n{'=' * len(title)}\n\n{hero}{s['summary']}\n\n{cards}",
        )

        links = [
            f":doc:`generativeaikit.{name} hub </_generated/subpackages/{name}>`",
            f":doc:`History </history/{s['history_doc']}>`",
            f":doc:`Examples </{s['examples_doc']}>`",
            f":doc:`Exercises </exercises/{name}>`",
            f":doc:`API reference </api/{name}>`",
        ]
        _write(
            out / "nav" / f"{name}.rst", f".. container:: subpkg-nav\n\n   {' · '.join(links)}\n"
        )


def _resolve_reexport(app, env, node, contnode):
    """Resolve a py ref to a re-exported or unqualified generativeaikit name at its documented path.

    Objects are documented where they are defined (``generativeaikit.neural.core.tensor.Tensor``),
    but docstrings refer to them as ``generativeaikit.neural.Tensor`` or bare ``Tensor``. Bare
    names are looked up in the current module and then each parent package.
    """
    import importlib

    if node.get("refdomain") != "py":
        return None
    target = node["reftarget"]
    module = node.get("py:module") or ""
    parts = module.split(".") if module else []
    candidates = [target] if target.startswith("generativeaikit.") else []
    candidates += [".".join(parts[:i] + [target]) for i in range(len(parts), 0, -1)]
    for cand in candidates:
        path = cand.split(".")
        for i in range(len(path) - 1, 0, -1):
            try:
                obj = importlib.import_module(".".join(path[:i]))
            except ImportError:
                continue
            try:
                for attr in path[i:]:
                    obj = getattr(obj, attr)
            except AttributeError:
                break
            mod = getattr(obj, "__module__", None)
            qual = getattr(obj, "__qualname__", None)
            if isinstance(mod, str) and isinstance(qual, str) and mod.startswith("generativeaikit"):
                full = f"{mod}.{qual}"
                if full != target:
                    py = env.get_domain("py")
                    return py.resolve_xref(
                        env, node["refdoc"], app.builder, node["reftype"], full, node, contnode
                    ) or py.resolve_xref(
                        env, node["refdoc"], app.builder, "obj", full, node, contnode
                    )
            break
    return None


def _homepage_at_site_root(app, pagename, templatename, context, doctree):
    """Give the homepage the site root, not /index.html, as its one address.

    External links point at the root. With index.html as the canonical URL,
    search engines treat the root as an alternate page and don't index it.
    """
    if pagename != app.config.root_doc or app.builder.name != "html":
        return
    root = app.config.html_baseurl
    context["pageurl"] = root
    context["metatags"] = context.get("metatags", "").replace(
        f'content="{root}index.html"', f'content="{root}"'
    )
    app.sitemap_links.put(("", None))


def setup(app):
    app.connect("builder-inited", _generate_subpackage_docs)
    # Before sphinx-gallery (priority 500) decides which examples to skip.
    app.connect("builder-inited", gallery_cache.refresh, priority=100)
    app.connect("build-finished", gallery_cache.save_mtimes)
    app.connect("missing-reference", _resolve_reexport)
    # After the theme and sphinxext-opengraph have set their own URLs.
    app.connect("html-page-context", _homepage_at_site_root, priority=900)
