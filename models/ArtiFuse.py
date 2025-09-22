import torch
import torch.nn as nn
from models.clip import clip
import torch.nn.functional as F
from utils import APV,SRMConv2d_simple
from models.convnext import convnext_small,convnext_base
class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, activation=nn.ReLU, dropout_rate=0.0):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()

        self.layers.append(nn.Linear(input_size, hidden_sizes[0]))
        self.layers.append(activation())
        if dropout_rate > 0:
            self.layers.append(nn.Dropout(dropout_rate))

        for i in range(len(hidden_sizes) - 1):
            self.layers.append(nn.Linear(hidden_sizes[i], hidden_sizes[i + 1]))
            self.layers.append(activation())
            if dropout_rate > 0:
                self.layers.append(nn.Dropout(dropout_rate))

        self.layers.append(nn.Linear(hidden_sizes[-1], output_size))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
class srmModel(nn.Module):
    def __init__(self,opt):
        super().__init__()
        self.resize = lambda x: F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        self.HNP = SRMConv2d_simple()
        self.f_extractor2 = convnext_base(pretrained=True, in_22k=False)
        self.classifier = MLP(input_size=1000, hidden_sizes=[500, 250], output_size=2, dropout_rate=0.4)
    def forward(self, img,H,L):
        srm=self.HNP(H)
        f_srm = self.f_extractor2(srm)
        y = self.classifier(f_srm)
        return y
class apvModel(nn.Module):
    def __init__(self,opt):
        super().__init__()
        self.resize = lambda x: F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        self.f_extractor1 = convnext_base(pretrained=True, in_22k=False)
        self.classifer = MLP(input_size=1000, hidden_sizes=[500, 250], output_size=2, dropout_rate=0.4)
    def forward(self, img,H,L):
        var = APV(H)
        f_var = self.f_extractor1(var)
        y = self.classifer(f_var)
        return y
class artifactModel(nn.Module):
    def __init__(self,opt):
        super().__init__()
        self.resize = lambda x: F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        self.SRM = SRMConv2d_simple()
        self.f_extractor1 = convnext_base(pretrained=True, in_22k=False)

        self.f_extractor2 = convnext_base(pretrained=True, in_22k=False)
        # self.attention = nn.MultiheadAttention(embed_dim=1000, num_heads=10, batch_first=True)
        self.relu = nn.ReLU()
        self.gate = MLP(input_size=1000 * 2, hidden_sizes=[1000, 500], output_size=2, dropout_rate=0.4)
        self.gate.add_module("softmax", nn.Softmax(dim=1))
        self.gate.add_module("dropout", nn.Dropout(0.3))
        self.classifer = MLP(input_size=1000, hidden_sizes=[500, 250], output_size=2, dropout_rate=0.4)

    def forward(self, img,H,L):
        var = APV(H)
        srm = self.SRM(L)

        var = self.resize(var)
        srm = self.resize(srm)

        f_var = self.f_extractor1(var)
        f_srm = self.f_extractor2(srm)

        weights = self.gate(torch.cat([f_var, f_srm], dim=1))
        weights = weights.unsqueeze(2)
        weights = weights.expand(-1, -1, 1000)

        artf = weights[:, 0, :] * f_var + weights[:, 1, :] * f_srm

        # fused_features=torch.cat([artf.unsqueeze(1),sef.unsqueeze(1)],dim=1)
        # fused_features=self.attetion(fused_features,fused_features,fused_features)[0]

        # y = self.MLP1(fused_features.reshape(fused_features.shape[0], -1))
        y = self.classifer(artf)
        return y

class MLP(nn.Module):
    def __init__(self, layer_dims, act=nn.ReLU):
        super(MLP, self).__init__()
        layers = []
        for i in range(len(layer_dims) - 1):
            layers.append(nn.Linear(layer_dims[i], layer_dims[i + 1]))
            if i < len(layer_dims) - 2:
                layers.append(act())
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


class SemAlign(nn.Module):
    def __init__(self, img_f_agg_dims=768, tkn_dims=768):
        super().__init__()
        self.img_f_agg2tkndim = MLP((img_f_agg_dims + tkn_dims, tkn_dims, tkn_dims), act=nn.Tanh)

    def forward(self, img_f, tkns):
        y = tkns
        x = img_f.unsqueeze(dim=1).expand(-1, y.shape[0], -1)
        y = y.unsqueeze(0).expand(img_f.shape[0], -1, -1)
        x = torch.concat((x, y), dim=2)
        tkns = self.img_f_agg2tkndim(x)
        return tkns

class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class SemEnhancer(nn.Module):
    def __init__(self, clip_model, classnames=["real", "synthetic"], opt=None):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = opt.num_context_embedding
        ctx_dim = clip_model.ln_final.weight.shape[0]

        ctx_init = opt.init_context_embedding

        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            prompt = clip_model.tokenize(ctx_init)
            n_ctx = (prompt != 0).sum(dim=1).item() - 1
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            ctx_vectors = torch.empty(n_ctx, ctx_dim)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)
        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [prompt_prefix + ' . ' + 'This iamge is' + ' ' + name + " . " for name in classnames]

        self.tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(self.tokenized_prompts)
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])

        d_model = clip_model.ln_final.weight.shape[0]
        self.norm1 = nn.LayerNorm(d_model)
        self.text_embeding_enhancer = SemAlign()

    def forward(self, im_features):
        prefix = self.token_prefix
        suffix = self.token_suffix
        ctx = self.ctx

        etkn = ctx.unsqueeze(dim=0).repeat(im_features.shape[0], 1, 1)
        etkn1 = self.text_embeding_enhancer(img_f=im_features, tkns=ctx)
        etkn = etkn + etkn1
        etkn = self.norm1(etkn)
        enhancedprompt = []
        for etkn_i in etkn:
            etkn_i = etkn_i.unsqueeze(0).expand(self.n_cls, -1, -1)
            eprompt_i = torch.cat([etkn_i, prefix, suffix], dim=1)
            enhancedprompt.append(eprompt_i)
        enhancedprompt = torch.stack(enhancedprompt)
        return enhancedprompt

class SemExtractor(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.clip_model, _ = clip.load(opt.pretrained_model_path, device='cpu')
        for param in self.clip_model.parameters():
            param.requires_grad = False
        self.txt_encoder = TextEncoder(self.clip_model)
        self.image_encoder = self.clip_model.visual
        self.tokenize_prompts = SemEnhancer(clip_model=self.clip_model, opt=opt)
        self.image_encoder = self.clip_model.visual
        self.text_encoder = TextEncoder(self.clip_model)
        self.logit_scale = self.clip_model.logit_scale
        self.dtype = self.clip_model.dtype

    def forward(self, img):
        with torch.no_grad():
            img_f = self.image_encoder(img)
            img_f_norm = img_f / img_f.norm(dim=-1, keepdim=True)
        enhanced_prompt = self.tokenize_prompts(img_f_norm)

        txt_f = []
        for enhanced_prompt_i in enhanced_prompt:
            txt_f_i = self.txt_encoder(prompts=enhanced_prompt_i, tokenized_prompts=self.tokenize_prompts.tokenized_prompts)
            txt_f.append(txt_f_i)
        txt_f = torch.stack(txt_f)
        txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
        img_f_norm = img_f_norm.unsqueeze(1).repeat_interleave(2, dim=1)

        score = F.cosine_similarity(img_f_norm, txt_f, dim=-1)
        return score
class fuseModel(nn.Module):
    def __init__(self,opt):
        super().__init__()
        self.resize = lambda x: F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        self.SRM=SRMConv2d_simple()
        self.SEF=SemExtractor(opt)
        self.f_extractor1=convnext_base(pretrained=True,in_22k=False)
        self.f_extractor2=convnext_base(pretrained=True,in_22k=False)
        # self.attention = nn.MultiheadAttention(embed_dim=1000, num_heads=10, batch_first=True)
        self.gate=MLP(input_size=1000 * 2, hidden_sizes=[1000, 500], output_size=2,dropout_rate=0.4)
        self.gate.add_module("softmax", nn.Softmax(dim=1))
        self.gate.add_module("dropout", nn.Dropout(0.3))
        self.classifier=MLP(input_size=1000, hidden_sizes=[ 500,250], output_size=2,dropout_rate=0.4)


    def forward(self, img, H, L):

        var = APV(H)
        srm = self.SRM(L)

        var=self.resize(var)
        srm = self.resize(srm)

        y1=self.SEF(img)
        f_var=self.f_extractor1(var)
        f_srm=self.f_extractor2(srm)

        weights = self.gate(torch.cat([f_var, f_srm], dim=1))
        weights = weights.unsqueeze(2)
        weights = weights.expand(-1, -1, 1000)

        art = weights[:,0,:] * f_var + weights[:,1,:] * f_srm
        # fused_features=torch.cat([artf.unsqueeze(1),sef.unsqueeze(1)],dim=1)
        # fused_features=self.attetion(fused_features,fused_features,fused_features)[0]

        # y = self.MLP1(fused_features.reshape(fused_features.shape[0], -1))
        y2 = self.classifier(art)
        return y1,y2