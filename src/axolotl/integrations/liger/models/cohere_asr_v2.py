"""Liger non-loss kernels for Cohere Transcribe 2 (encoder and decoder)."""


def apply_liger_cohere_asr_v2(rope=False, rms_norm=False, glu_activation=False):
    from liger_kernel.transformers.rms_norm import LigerRMSNorm
    from liger_kernel.transformers.rope import liger_rotary_pos_emb
    from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
    from transformers.models.cohere_asr_v2 import modeling_cohere_asr_v2

    class LigerRMSNormForCohereAsrV2(LigerRMSNorm):
        # an in-place backward overwrites dY, which the residual branches still read
        def __init__(self, hidden_size, eps=1e-6):
            super().__init__(hidden_size, eps, in_place=False)

    if rope:
        modeling_cohere_asr_v2.apply_rotary_pos_emb = liger_rotary_pos_emb
    if rms_norm:
        modeling_cohere_asr_v2.CohereAsrV2RMSNorm = LigerRMSNormForCohereAsrV2
    if glu_activation:
        # the encoder's projection biases stay inside the Linear layers around the fused SiLU-mul
        modeling_cohere_asr_v2.CohereAsrV2EncoderFeedForward.forward = (
            LigerSwiGLUMLP.forward
        )
        modeling_cohere_asr_v2.CohereAsrV2DecoderMLP.forward = LigerSwiGLUMLP.forward
