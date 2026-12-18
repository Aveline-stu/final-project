import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # [49408,512]
        self.position = weights['positional_embedding']    # [77,512]
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']       # [512,512]

    def embed(self, tokens):
        """Provided: Look up word vectors and add the learned positions."""
        # Step 1: Gather one 512-feature vector per token; [B,77,512].
        words = self.embedding[tokens]

        # Step 2: Add positions by broadcasting over the batch axis.
        return words + self.position

    def __call__(self, tokens):
        """TODO-07: Pool the EOT text token and return unit vectors; [B,512]."""
        # Step 1: Look up word vectors and add positions; [B,77,512]. (provided)
        x = self.embed(tokens)

        # Step 2: Run all 12 Transformer layers, hiding future tokens. [TODO-07]
        # This actual OpenCLIP tower uses causal attention without a padding mask.
        #raise NotImplementedError("TODO-07 Step 2")
        for blk in self.blocks:
            x = blk(x, causal=True)
        # Step 3: Apply feature normalization to all output tokens; [B,77,512]. (provided)
        x = self.post_norm(x)

        # Step 4: Locate the first EOT=49407 token for each sample; [B]. [TODO-07]
        # EOT is the largest token ID; a basic loop also handles EOT inside user text.
        #raise NotImplementedError("TODO-07 Step 4")
        B = tokens.shape[0]
        eot_positions = np.zeros(B, dtype=int)
        for b_idx in range(B):
            seq = tokens[b_idx]
            pos = np.where(seq == 49407)[0][0]   # 取本batch第一条eot下标
            eot_positions[b_idx] = pos
        # Step 5: Slice one EOT vector per sample, then stack; [B,512]. [TODO-07]
        #raise NotImplementedError("TODO-07 Step 5")
        output = np.zeros((B, 512), dtype=np.float32)
        for b_idx in range(B):
            output[b_idx] = x[b_idx, eot_positions[b_idx], :]
        # Step 6: Project pooled vectors into the shared space; [B,512]. [TODO-07]
        # text_projection is [in,out]; do NOT transpose it.
        #raise NotImplementedError("TODO-07 Step 6")
        output = output @ self.projection
        # Step 7: Sum squared features, then take sqrt for row lengths; [B,1]. (provided)
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 8: Clamp lengths below 1e-12 with boolean indexing. (provided)
        lengths[lengths < 1e-12] = 1e-12

        # Step 9: Divide each vector by its length using broadcasting; [B,512]. (provided)
        return output / lengths
