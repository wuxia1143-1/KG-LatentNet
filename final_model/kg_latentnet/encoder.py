"""Experimental knowledge-constrained, treatment-driven two-response state model.

States retain biomarker node coordinates. A diagonal observation decoder is
evaluated BEFORE assimilating each actual observation. No endpoint labels enter
forward(). Clinical calibration is a separately fitted, training-only offset.
The imposed kernel families are computational assumptions, not proven biology.
"""
import math
import torch
from torch import nn


MODES = ('full', 'no_short', 'no_delayed', 'no_gate', 'no_knowledge',
         'equal_tau', 'shared_response', 'random_prior', 'no_aux')


class PriorResponseKG(nn.Module):
    def __init__(self, static_dim, prior, treatment_prior, continuous_mask,
                 mode='full', context_width=8):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        p = torch.as_tensor(prior, dtype=torch.float32).clone()
        p.fill_diagonal_(0.)
        tx = torch.as_tensor(treatment_prior, dtype=torch.float32).clone()
        if mode == 'random_prior':
            generator = torch.Generator().manual_seed(20261103)
            order = torch.randperm(len(p), generator=generator)
            therapy_order = torch.randperm(len(tx), generator=generator)
            p = p[order][:, order]
            tx = tx[therapy_order][:, order]
        self.register_buffer('prior', p)
        self.register_buffer('tx_prior', tx)
        self.register_buffer('eye', torch.eye(len(p)))
        self.register_buffer('continuous_mask', torch.as_tensor(continuous_mask))
        self.edge_adaptation = nn.Parameter(torch.zeros_like(p))
        self.tx_adaptation = nn.Parameter(torch.zeros_like(tx))
        self.static_context = nn.Sequential(nn.Linear(static_dim + 1, context_width), nn.Tanh())
        self.node_modulator = nn.Linear(context_width, len(p))
        self.therapy_modulator = nn.Linear(context_width, len(tx))
        self.gate = nn.Linear(context_width + 4, 2)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        # Start at 1 and 12 months; learn ordered bounded computational times.
        self.raw_short = nn.Parameter(torch.tensor(math.log((1. - .25) / (3. - 1.))))
        self.raw_delayed = nn.Parameter(torch.tensor(math.log((12. - 3.) / (24. - 12.))))
        self.input_gains = nn.Parameter(torch.zeros(3))
        self.node_readout = nn.Parameter(torch.zeros(len(p)))
        self.decoder_short = nn.Parameter(torch.ones(len(p)) * .1)
        self.decoder_delayed = nn.Parameter(torch.ones(len(p)) * .1)

    def time_constants(self):
        short = .25 + 2.75 * torch.sigmoid(self.raw_short)
        delayed = 3. + 21. * torch.sigmoid(self.raw_delayed)
        if self.mode == 'equal_tau':
            delayed = short
        return short, delayed

    def matrices(self):
        if self.mode == 'no_knowledge':
            # Same registered coefficient arrays, learned without the medical
            # support/sign/magnitude assumptions; no other module is frozen.
            p = .1 * torch.tanh(self.edge_adaptation) * (1. - self.eye)
            tx = .1 * torch.tanh(self.tx_adaptation)
        else:
            p = self.prior * torch.exp(.25 * torch.tanh(self.edge_adaptation))
            tx = self.tx_prior * torch.exp(.25 * torch.tanh(self.tx_adaptation))
        return p, tx

    def flow(self, short, delayed, gap):
        """Exact two-compartment response and its interval integrals.

        S'=-S/tau_s, L'=S/tau_l-L/tau_l. S jumps on an input event;
        L is continuous. Equal-tau control uses the analytic repeated-pole limit.
        """
        ts, tl = self.time_constants()
        es = torch.exp(-gap / ts)
        el = torch.exp(-gap / tl)
        is_ = ts * (-torch.expm1(-gap / ts)) * short
        if self.mode == 'equal_tau':
            coupling = gap / ts * es
            il = ts * (-torch.expm1(-gap / ts)) * delayed
            il = il + ts * (1. - es * (1. + gap / ts)) * short
        else:
            coupling = ts / (tl - ts) * (el - es)
            il = tl * (-torch.expm1(-gap / tl)) * delayed
            il = il + ts / (tl - ts) * (tl * (-torch.expm1(-gap / tl))
                                      - ts * (-torch.expm1(-gap / ts))) * short
        return es * short, el * delayed + coupling * short, is_, il

    def propagate(self, innovation, therapy, context):
        p, tx = self.matrices()
        # Bounded patient/time modulation changes existing signed edges only.
        therapy_gain = torch.exp(.25 * torch.tanh(self.therapy_modulator(context)))
        treatment_message = (therapy * therapy_gain) @ tx
        treatment_message = treatment_message / tx.abs().sum(0).clamp_min(1.)
        node_gain = torch.exp(.25 * torch.tanh(self.node_modulator(context)
                                             + torch.tanh(treatment_message)))
        source = innovation + treatment_message
        adaptive = p.unsqueeze(0) * node_gain.unsqueeze(-1)
        adaptive = adaptive / adaptive.abs().sum(1, keepdim=True).clamp_min(1.)
        neighbor = torch.bmm(source.unsqueeze(1), adaptive).squeeze(1)
        gains = torch.nn.functional.softplus(self.input_gains)
        drive = torch.tanh(gains[0] * innovation + gains[1] * neighbor
                           + gains[2] * treatment_message)
        return drive, adaptive

    def forward(self, batch, traces=False):
        x, mask = batch['dynamic_features'], batch['dynamic_mask']
        therapy, dt = batch['treatment_features'], batch['delta_time']
        b, t, d = x.shape
        baseline = batch['baseline_tbr_b'].reshape(b, 1)
        context = self.static_context(torch.cat([batch['static_features'], baseline], -1))
        short = torch.zeros(b, d, device=x.device, dtype=x.dtype)
        delayed_driver = torch.zeros_like(short)
        delayed = torch.zeros_like(short)
        last = torch.zeros_like(short)
        ever = torch.zeros_like(short)
        last_ready = torch.zeros_like(short)
        accumulated = torch.zeros_like(short)
        age = torch.zeros_like(short)
        fast_tx = torch.zeros_like(therapy[:, 0])
        counts = torch.zeros(b, device=x.device)
        aux_sum = torch.zeros_like(counts)
        states_s, states_l, weights, previews = [], [], [], []
        ts, _ = self.time_constants()
        gate = torch.ones(b, 2, device=x.device, dtype=x.dtype) * .5
        for k in range(t):
            gap = dt[:, k:k+1].clamp_min(0.)
            int_s = ts * (-torch.expm1(-gap / ts)) * short
            short = short * torch.exp(-gap / ts)
            if self.mode == 'shared_response':
                int_l = ts * (-torch.expm1(-gap / ts)) * delayed
                delayed = delayed * torch.exp(-gap / ts)
            else:
                delayed_driver, delayed, _, int_l = self.flow(delayed_driver, delayed, gap)
            accumulated = accumulated + int_s * self.decoder_short + int_l * self.decoder_delayed
            age = age + gap * ever
            # This forecast has not seen x[:,k], its mask or current treatment.
            forecast = last + accumulated
            if traces:
                previews.append(forecast)
            continuous = mask[:, k] * ever * self.continuous_mask * (age > 0).to(x.dtype) * last_ready
            cell_loss = torch.nn.functional.smooth_l1_loss(forecast, x[:, k], reduction='none')
            aux_sum = aux_sum + (cell_loss * continuous).sum(-1)
            counts = counts + continuous.sum(-1)
            observed = mask[:, k] > 0
            innovation = torch.where(observed, x[:, k] - last, torch.zeros_like(last))
            last = torch.where(observed, x[:, k], last)
            ever = torch.maximum(ever, mask[:, k])
            last_ready = torch.where(observed, batch['forecast_allowed'][:, k:k+1].expand_as(last_ready), last_ready)
            accumulated = torch.where(observed, torch.zeros_like(accumulated), accumulated)
            age = torch.where(observed, torch.zeros_like(age), age)
            fast_tx = fast_tx * torch.exp(-gap / ts) + therapy[:, k]
            # Recorded events are exogenous. No physiology -> therapy update.
            drive, adjacency = self.propagate(innovation, therapy[:, k], context)
            active = (mask[:, k].sum(-1) > 0) | (therapy[:, k].abs().sum(-1) > 0)
            freshness = (ever * torch.exp(-age / ts)).mean(-1, keepdim=True)
            gate_features = torch.cat([context, torch.log1p(fast_tx.sum(-1, keepdim=True)),
                                       freshness, short.abs().mean(-1, keepdim=True),
                                       delayed.abs().mean(-1, keepdim=True)], -1)
            next_gate = torch.softmax(self.gate(gate_features), -1)
            if self.mode == 'no_gate':
                next_gate = next_gate * 0. + .5
            if self.mode == 'no_short':
                next_gate = next_gate * 0. + next_gate.new_tensor([0., 1.])
            elif self.mode == 'no_delayed':
                next_gate = next_gate * 0. + next_gate.new_tensor([1., 0.])
            gate = torch.where(active.unsqueeze(-1), next_gate, gate)
            short = short + .1 * drive * gate[:, :1] * active.unsqueeze(-1)
            delayed_driver = delayed_driver + .1 * drive * gate[:, 1:] * active.unsqueeze(-1)
            if self.mode == 'shared_response':
                delayed = delayed + .1 * drive * gate[:, 1:] * active.unsqueeze(-1)
            if traces:
                states_s.append(short)
                states_l.append(delayed)
                weights.append(torch.where(active.unsqueeze(-1), gate, torch.zeros_like(gate)))
        end_gap = batch['time_to_endpoint'].reshape(-1, 1).clamp_min(0.)
        short = short * torch.exp(-end_gap / ts)
        if self.mode == 'shared_response':
            delayed = delayed * torch.exp(-end_gap / ts)
        else:
            _, delayed, _, _ = self.flow(delayed_driver, delayed, end_gap)
        # No direct raw-input endpoint bypass. The same node readout is used for
        # both branches; fusion has already gated the event-level state inputs.
        short_contribution = (torch.tanh(short) * self.node_readout).sum(-1)
        delayed_contribution = (torch.tanh(delayed) * self.node_readout).sum(-1)
        correction = short_contribution + delayed_contribution
        # Offsets are supplied by separate patient-cross-fitted clinical training.
        prediction = batch['clinical_offset'].reshape(-1) + correction
        available = (counts > 0).to(x.dtype)
        auxiliary = (aux_sum / counts.clamp_min(1.) * available).sum() / available.sum().clamp_min(1.)
        penalty = .001 * (self.edge_adaptation.square().mean() + self.tx_adaptation.square().mean())
        result = dict(y_pred=prediction, correction=correction,
                      short_contribution=short_contribution, delayed_contribution=delayed_contribution,
                      gate=gate, short_state=short, delayed_state=delayed,
                      aux_loss=auxiliary, aux_pairs=counts.sum(), prior_penalty=penalty,
                      taus=torch.stack(self.time_constants()))
        if traces:
            result.update(preassimilation_forecasts=torch.stack(previews, 1),
                          short_trajectory=torch.stack(states_s, 1),
                          delayed_trajectory=torch.stack(states_l, 1),
                          branch_weights=torch.stack(weights, 1),
                          final_adjacency=adjacency)
        return result



class AlignedResponseKG(PriorResponseKG):
    def __init__(self,*args,confidence=False,reliability=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.confidence=confidence;self.reliability=reliability
        self.output_reliability=nn.Linear(4,1) if reliability else nn.Identity()
        if reliability:
            nn.init.zeros_(self.output_reliability.weight)
            nn.init.constant_(self.output_reliability.bias,1.3862943611198906)

    def matrices(self):
        if not self.confidence or self.mode=='no_knowledge':return super().matrices()
        return self.prior*(2*torch.sigmoid(self.edge_adaptation)),self.tx_prior*(2*torch.sigmoid(self.tx_adaptation))

    def load_observation_pretrain(self,state):
        state={k:v.clone() for k,v in state.items()}
        if self.confidence and self.mode!='no_knowledge':
            # Match the previous propagation exactly at initialization.
            for name in ['edge_adaptation','tx_adaptation']:
                gain=torch.exp(.25*torch.tanh(state[name]));state[name]=torch.log(gain/(2.-gain))
        result=self.load_state_dict(state,strict=False)
        assert not result.unexpected_keys
        assert set(result.missing_keys)==({'output_reliability.weight','output_reliability.bias'} if self.reliability else set())

    def endpoint_features(self,result,batch):
        f=torch.tanh(result['short_state'])+torch.tanh(result['delayed_state'])
        if not self.reliability:return f
        observed=batch['dynamic_mask'];tx=batch['treatment_features']
        active=(observed.sum(-1)>0)|(tx.abs().sum(-1)>0)
        n=active.sum(1,keepdim=True).to(f.dtype).clamp_min(1.)
        features=torch.cat([torch.log1p(n),observed.sum((1,2)).unsqueeze(1)/(n*observed.shape[-1]),
            torch.log1p(batch['time_to_endpoint'].reshape(-1,1).clamp_min(0.)),
            (tx.abs().sum(-1)>0).sum(1,keepdim=True).to(f.dtype)/n],1)
        return f*torch.sigmoid(self.output_reliability(features))


class SourceResponse(AlignedResponseKG):
    def __init__(self,*args,config,**kwargs):
        super().__init__(*args,**kwargs)
        self.config = config

    def propagate(self,innovation,therapy,context):
        transform, threshold, width = self.config
        if transform=="log":
            innovation = threshold*torch.asinh(innovation/threshold)
        elif transform=="bounded":
            innovation = innovation*torch.rsqrt(1.+(innovation/threshold).square())
        if width==1.:
            return super().propagate(innovation,therapy,context)
        p, tx = self.matrices()
        therapy_gain = torch.exp(.25*torch.tanh(self.therapy_modulator(context)))
        message = ((therapy*therapy_gain)@tx)/tx.abs().sum(0).clamp_min(1.)
        node_gain = torch.exp(.25*torch.tanh(self.node_modulator(context)+torch.tanh(message)))
        adaptive = p.unsqueeze(0)*node_gain.unsqueeze(-1)
        adaptive = adaptive/adaptive.abs().sum(1,keepdim=True).clamp_min(1.)
        neighbor = torch.bmm((innovation+message).unsqueeze(1),adaptive).squeeze(1)
        gain = torch.nn.functional.softplus(self.input_gains)
        drive = gain[0]*innovation+gain[1]*neighbor+gain[2]*message
        return width*torch.tanh(drive/width),adaptive


def lab_schema(ds):
    return [0. if n in ['事件','检查项目','是否新发心脑血管疾病'] else 1. for n in ds['feature_names']['dynamic_features']]


def make_model(ds, train, p, tx, ckpt):
    model = AlignedResponseKG(train["static_features"].shape[1], p.cpu(), tx, lab_schema(ds),
                              mode=ckpt["mode"], confidence=True, reliability=True).to(p.device)
    model.load_state_dict(ckpt["state"])
    return model


def model_for(ds, prior, therapy, env, checkpoint):
    model = SourceResponse(env["train"]["static_features"].shape[1], prior.cpu(), therapy,
                           lab_schema(ds), mode="full", confidence=True, reliability=True,
                           config=("identity", 1., 20.)).to(prior.device)
    model.load_state_dict(checkpoint["state"])
    return model.eval()
