import numpy as np
from .anchors import clinical_predict, forest_predictions
from .inputs import batch
from .encoder import model_for
from .residual_head import fit, predict
from .design import trajectories, feature, prepare, estimate, fit_revision, interval_features, aggregate

MAX_EXTRA = .05
READERS = {
    "soft": ("soft_cap", "guarded_mae", .12),
    "previous": ("previous", "guarded_mae", .35),
    "interval": ("duration", "mae", .12),
    "delayed": ("delayed_duration", "mse", 1.2),
}

def final_forecast(predictions, bounds):
    soft = predictions["soft"]
    weight = .375 * np.clip(np.abs(soft - predictions["interval"]) / .025, 0., 1.)
    robust = soft + weight * (predictions["previous"] - soft)
    update = np.clip(.4 * (predictions["delayed"] - predictions["drift"]), -.02, .02)
    return np.clip(robust + update, *bounds)


def basis(b, center, spread):
    z = (b-center)/spread
    return np.column_stack([np.ones(len(b)), z, z*z])


def fit_overlap(ft, env):
    b, gap, c, f = (env[k] for k in ('b','gap','c','f'))
    center, spread = float(b.mean()), max(float(b.std()), .05)
    q = basis(b, center, spread)
    h = np.log1p(gap)
    hm, hs = float(h.mean()), max(float(h.std()), .05)
    d = (f-c[:, None]).mean(1, keepdims=True)
    d = np.column_stack([d, d*np.tanh((h-hm)/hs)[:, None]])
    projection = np.linalg.lstsq(q, d, rcond=None)[0]
    d -= q @ projection
    ds = np.maximum(np.sqrt(np.mean(d*d, axis=0)), .02)
    d /= ds
    gram = d.T @ d + .1*len(d)*np.eye(d.shape[1])
    slopes = {k: np.linalg.solve(gram, d.T @ ft[k]) for k in ('base','lab_repeats')}
    return center, spread, hm, hs, projection, ds, slopes


def overlap(ft, b, gap, c, f, transform):
    center, spread, hm, hs, projection, ds, slopes = transform
    d = (f-c[:, None]).mean(1, keepdims=True)
    h = np.tanh((np.log1p(gap)-hm)/hs)
    d = (np.column_stack([d, d*h[:, None]])-basis(b, center, spread) @ projection) / ds
    return {k: ft[k]-d @ beta for k,beta in slopes.items()}


def fit_normalizer(x, q):
    projection = np.linalg.lstsq(q, x, rcond=None)[0]
    centered = x - q @ projection
    return projection, np.maximum(np.sqrt(np.mean(centered**2, axis=0)), 1e-5)


def norm(x, q, spec):
    return (x - q @ spec[0])/spec[1]


def fit_scale(b, gap, residual):
    z = np.column_stack([b, np.log1p(gap)])
    center, spread = z.mean(0), np.maximum(z.std(0), .05)
    z = np.clip((z-center)/spread, -2.5, 2.5)
    target = np.log(np.abs(residual)+.05)
    coef = np.linalg.solve(z.T @ z + len(z)*np.eye(z.shape[1]), z.T @ (target-target.mean()))
    return center, spread, coef


def scale_at(b, gap, spec):
    center, spread, coef = spec
    z = np.clip((np.column_stack([b, np.log1p(gap)])-center)/spread, -2.5, 2.5)
    return np.exp(z @ coef).clip(.7, 1.4)


def clip_revision(z, has):
    z = z * has[:, None]
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True)/(2.*np.sqrt(z.shape[1])), 1.)


def fit_readout(ds, p, tx, env, ck, alpha, readers):
    model = model_for(ds, p, tx, env, ck)
    ft, view = trajectories(model, env['train'], env['graph'], tx)
    detrend = fit_overlap(ft, env)
    b, gap, c, f, st, y = (env[k] for k in ('b','gap','c','f','st','y'))
    states = overlap(ft, b, gap, c, f, detrend)
    base = dict(states, lab_repeats=np.column_stack([states['lab_repeats'], feature(view, .5, 'sum')]))
    args = (b, b, y, st, env['graph'])
    x, _, r, sigma, w, penalty, pair = prepare('repeats_with_degree', base, base, *args)
    scaling = fit_scale(b, gap, r)
    s = scale_at(b, gap, scaling)
    original = fit(states['base'], b, st+(y-st)/s, st, ck['head']['alpha'])
    coef = estimate('repeats_with_degree', (x, x, r/s, sigma, w*s, penalty, pair),
                              alpha, np.zeros(len(x)))[1]
    residual = (r-s*(x @ coef))/sigma
    ce = (c-y)/sigma
    b64 = b.astype(float)
    center, spread = b64.mean(), max(b64.std(), .05)
    q = basis(b64, center, spread)
    norm_base, norm_path = [fit_normalizer(base[k], q) for k in ('base','lab_repeats')]
    np.testing.assert_allclose(x, np.column_stack([norm(base['base'], q, norm_base),
                                                   norm(base['lab_repeats'], q, norm_path)]), atol=1e-9, rtol=1e-8)
    extras = interval_features(view)
    updates = {}
    for name, (key, loss, ridge) in readers.items():
        values, available = extras[key]
        transform = fit_normalizer(values, q)
        z = clip_revision(norm(values, q, transform), available)
        updates[name] = (key, transform, fit_revision(z, residual, ce, loss, ridge))
    return model, dict(detrend=detrend, scaling=scaling, original=original, coef=coef,
                       center=center, spread=spread, norm_base=norm_base, norm_path=norm_path,
                       sigma=sigma, updates=updates)


def predict_readout(model, state, data, env, c, f, b, gap, anchor):
    ft, view = trajectories(model, data, env['graph'], env['tx'])
    ft = overlap(ft, b, gap, c, f, state['detrend'])
    f_path = np.column_stack([ft['lab_repeats'], feature(view, .5, 'sum')])
    q = basis(b.astype(float), state['center'], state['spread'])
    x = np.column_stack([norm(ft['base'], q, state['norm_base']), norm(f_path, q, state['norm_path'])])
    s = scale_at(b, gap, state['scaling'])
    first = np.clip(anchor+s*(predict(state['original'], ft['base'], b, anchor)-anchor), *env['bounds'])
    drift = anchor+s*(x @ state['coef'])
    pairs = {'drift': np.clip([first, drift], *env['bounds'])}
    extra = interval_features(view)
    for name, (key, transform, coef) in state['updates'].items():
        z, has = extra[key]
        z = clip_revision(norm(z, q, transform), has)
        change = np.clip(state['sigma']*(z @ coef), -MAX_EXTRA, MAX_EXTRA)
        pairs[name] = np.clip([first, drift+change], *env['bounds'])
    return pairs


def deploy(ds, raw, indices, env, common, members, readers):
    anchor_model, forests, prep = common
    c = clinical_predict(anchor_model, ds, indices)
    f = forest_predictions(forests, raw[indices])
    anchor = .875*c + .125*f.mean(1)
    b = ds['baseline_tbr_b'].reshape(-1)[indices]
    gap = ds['time_to_endpoint'].reshape(-1)[indices].clip(min=0.)
    data = batch(ds, prep, indices, retain_terminal_clock=True)
    forecasts = [predict_readout(model, state, data, env, c, f, b, gap, anchor) for model,state in members]
    aggregated = {k: aggregate([x[k] for x in forecasts], anchor, env['bounds']) for k in ('drift', *readers)}
    return final_forecast(aggregated, env['bounds'])
