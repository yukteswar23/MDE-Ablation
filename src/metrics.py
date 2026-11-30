"""Training loss and per-image evaluation metrics shared by every experiment."""
import torch
import torch.nn.functional as F

BND_THR = 0.08          # |grad log depth| threshold defining the depth-boundary evaluation band
LOWTEX_TAU = 0.010      # 9x9 mean Sobel magnitude of grayscale RGB in [0,1]  (~27th percentile on NYUv2 test)
EIGEN = (22, 235, 20, 304)


def valid_mask(gt):
    return (gt > 1e-3) & (gt <= 10.0)


# ----------------------------------------------------------------------------- losses
def silog_l1_loss(log_pred, gt):
    """Scale-invariant log loss (Eigen et al., 2014; lambda=0.85) + 0.5 * L1 in log-depth space."""
    v = valid_mask(gt)
    if v.sum() == 0:
        return log_pred.sum() * 0.0
    diff = log_pred[v] - torch.log(gt[v])
    silog = torch.sqrt(torch.mean(diff ** 2) - 0.85 * torch.mean(diff) ** 2 + 1e-6)
    return silog + 0.5 * torch.mean(diff.abs())


# ----------------------------------------------------------------------------- masks for evaluation
def eval_boundary_band(gt):
    """Depth-boundary evaluation band: |grad log gt| > 0.08, dilated 3x3."""
    lg = torch.log(gt.clamp(min=1e-3))
    gx = F.pad((lg[..., 1:] - lg[..., :-1]).abs(), (0, 1, 0, 0))
    gy = F.pad((lg[..., 1:, :] - lg[..., :-1, :]).abs(), (0, 0, 0, 1))
    edges = (torch.sqrt(gx ** 2 + gy ** 2) > BND_THR).float()
    return F.max_pool2d(edges, 3, 1, 1) > 0.5


_SOBEL = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.0


def low_texture_mask(rgb01, tau=LOWTEX_TAU):
    """Reproducible RGB-only low-texture definition: 9x9 box mean of Sobel magnitude of luma < tau."""
    g = (0.299 * rgb01[:, 0] + 0.587 * rgb01[:, 1] + 0.114 * rgb01[:, 2]).unsqueeze(1)
    k = _SOBEL.to(rgb01).view(1, 1, 3, 3)
    gx = F.conv2d(g, k, padding=1)
    gy = F.conv2d(g, k.transpose(2, 3), padding=1)
    return F.avg_pool2d(torch.sqrt(gx ** 2 + gy ** 2), 9, 1, 4) < tau


def eigen_mask(shape, device):
    m = torch.zeros(shape, dtype=torch.bool, device=device)
    t, b, l, r = EIGEN
    m[..., t:b, l:r] = True
    return m


# ----------------------------------------------------------------------------- per-image metrics
PER_IMAGE_KEYS = ["absrel", "rmse", "rmse_log", "d1", "d2", "d3",
                  "bnd_absrel", "bnd_rmse", "grad_err", "bnd_grad_err",
                  "lt_absrel", "lt_rmse", "lt_grad_err", "lt_frac"]


def _grad_err(lp, lg, m):
    """Mean |d log pred - d log gt| over adjacent pairs that are both inside mask m."""
    mx = m[..., 1:] & m[..., :-1]
    my = m[..., 1:, :] & m[..., :-1, :]
    ex = ((lp[..., 1:] - lp[..., :-1]) - (lg[..., 1:] - lg[..., :-1])).abs()[mx]
    ey = ((lp[..., 1:, :] - lp[..., :-1, :]) - (lg[..., 1:, :] - lg[..., :-1, :])).abs()[my]
    n = ex.numel() + ey.numel()
    return float("nan") if n < 10 else float((ex.sum() + ey.sum()) / n)


@torch.no_grad()
def per_image_metrics(pred, gt, rgb01):
    """pred, gt: [B,1,H,W] metres; rgb01: [B,3,H,W] in [0,1]. Returns list of dicts (nan = undefined)."""
    em = eigen_mask(gt.shape, gt.device)
    band = eval_boundary_band(gt)
    lt = low_texture_mask(rgb01)
    res = []
    for i in range(gt.shape[0]):
        v = em[i] & valid_mask(gt[i])
        r = {k: float("nan") for k in PER_IMAGE_KEYS}
        if v.sum() == 0:
            res.append(r); continue
        p, g = pred[i][v], gt[i][v]
        lp_all, lg_all = torch.log(pred[i]), torch.log(gt[i].clamp(min=1e-3))
        ratio = torch.maximum(p / g, g / p)
        r["absrel"] = float(((p - g).abs() / g).mean())
        r["rmse"] = float(torch.sqrt(((p - g) ** 2).mean()))
        r["rmse_log"] = float(torch.sqrt(((torch.log(p) - torch.log(g)) ** 2).mean()))
        r["d1"] = float((ratio < 1.25).float().mean())
        r["d2"] = float((ratio < 1.25 ** 2).float().mean())
        r["d3"] = float((ratio < 1.25 ** 3).float().mean())
        r["grad_err"] = _grad_err(lp_all, lg_all, v)
        bv = v & band[i]
        if bv.sum() > 10:
            pb, gb = pred[i][bv], gt[i][bv]
            r["bnd_absrel"] = float(((pb - gb).abs() / gb).mean())
            r["bnd_rmse"] = float(torch.sqrt(((pb - gb) ** 2).mean()))
            r["bnd_grad_err"] = _grad_err(lp_all, lg_all, bv)
        lv = v & lt[i]
        r["lt_frac"] = float(lv.sum() / v.sum())
        if lv.sum() > 100:
            pl, gl = pred[i][lv], gt[i][lv]
            r["lt_absrel"] = float(((pl - gl).abs() / gl).mean())
            r["lt_rmse"] = float(torch.sqrt(((pl - gl) ** 2).mean()))
            r["lt_grad_err"] = _grad_err(lp_all, lg_all, lv)
        res.append(r)
    return res
