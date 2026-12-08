"""
buscas_e_irrestritos.py
=======================
Subrotinas de busca linear 1D (reaproveitadas e expandidas das Atividades 1 e 2)
e resolvedores de otimização irrestrita utilizados no laço interno dos métodos
de Penalidade Exterior e Lagrangeano Aumentado.

Métodos de Busca Linear atribuídos à dupla:
- GrupoAM: Bisseção (busca_linear_wolfe_bissecao)
- GrupoBM: Interpolação Quadrática/Cúbica (busca_linear_interpolacao_wolfe)
- GrupoCM: Regra de Armijo (busca_linear_armijo)

Resolvedores internos suportados:
- "bfgs_proprio": BFGS implementado do zero com busca linear forte de Wolfe
                  (Interpolação Quadrática/Cúbica + salvaguarda de Bisseção/Armijo)
- "scipy_bfgs":   scipy.optimize.minimize(..., method="BFGS")
- "sr1":          Quase-Newton SR1 com salvaguarda (reaproveitado da Atividade 2)
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple
import numpy as np
from scipy.optimize import minimize


# ==============================================================================
# SUBROTINAS DE BUSCA LINEAR 1D (ATRIBUÍDAS À DUPLA: ARMIJO, BISSEÇÃO, INTERPOLAÇÃO)
# ==============================================================================

def busca_linear_armijo(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    d: np.ndarray,
    fx: float,
    gx: np.ndarray,
    alpha_init: float = 1.0,
    c1: float = 1e-4,
    rho: float = 0.5,
    max_iter: int = 60,
) -> Tuple[float, float, int]:
    """
    GrupoCM: Busca linear inexata pela Regra de Armijo (Backtracking).
    Reaproveitada da Atividade 2 com retorno de f_novo para evitar recomputação.
    """
    alpha = float(alpha_init)
    slope = float(np.dot(gx, d))
    n_fev = 0

    if slope >= 0.0:
        d = -gx
        slope = -float(np.dot(gx, gx))

    f_novo = fx
    for _ in range(max_iter):
        x_novo = x + alpha * d
        f_novo = float(f(x_novo))
        n_fev += 1
        if np.isfinite(f_novo) and f_novo <= fx + c1 * alpha * slope:
            return alpha, f_novo, n_fev
        alpha *= rho
        if alpha < 1e-16:
            break

    return alpha, f_novo, n_fev


def busca_linear_wolfe_bissecao(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    d: np.ndarray,
    fx: float,
    gx: np.ndarray,
    c1: float = 1e-4,
    c2: float = 0.9,
    max_iter: int = 45,
) -> Tuple[float, float, np.ndarray, int, int]:
    """
    GrupoAM: Busca linear com condições de Wolfe Fortes via Bisseção.
    Reaproveitada e aprimorada a partir da Atividade 2.
    """
    slope0 = float(np.dot(gx, d))
    if slope0 >= 0.0:
        alpha, f_novo, n_fev = busca_linear_armijo(f, x, -gx, fx, gx)
        g_novo = grad(x + alpha * (-gx))
        return alpha, f_novo, g_novo, n_fev, 1

    alpha = 1.0
    alpha_low = 0.0
    alpha_high: Optional[float] = None
    n_fev, n_gev = 0, 0

    norm_d = float(np.linalg.norm(d))
    if norm_d > 1e6:
        alpha = min(1.0, 1.0 / norm_d)

    f_melhor = fx
    g_melhor = gx
    alpha_melhor = 0.0

    for _ in range(max_iter):
        x_novo = x + alpha * d
        f_novo = float(f(x_novo))
        n_fev += 1

        if (not np.isfinite(f_novo)) or (f_novo > fx + c1 * alpha * slope0):
            alpha_high = alpha
            alpha = 0.5 * (alpha_low + alpha_high)
        else:
            g_novo = grad(x_novo)
            n_gev += 1
            if f_novo < f_melhor:
                f_melhor, g_melhor, alpha_melhor = f_novo, g_novo, alpha

            slope_novo = float(np.dot(g_novo, d))
            if abs(slope_novo) <= -c2 * slope0:
                return alpha, f_novo, g_novo, n_fev, n_gev

            if slope_novo >= 0.0:
                alpha_high = alpha
                alpha = 0.5 * (alpha_low + alpha_high)
            else:
                alpha_low = alpha
                if alpha_high is None:
                    alpha = min(alpha * 2.0, 1e6)
                else:
                    alpha = 0.5 * (alpha_low + alpha_high)

        if alpha_high is not None and abs(alpha_high - alpha_low) <= 1e-15 * max(1.0, alpha_high):
            break

    if alpha_melhor > 0.0:
        return alpha_melhor, f_melhor, g_melhor, n_fev, n_gev

    # Fallback seguro via Armijo caso a bisseção não feche em max_iter
    alpha, f_novo, fev_a = busca_linear_armijo(f, x, d, fx, gx)
    g_novo = grad(x + alpha * d)
    return alpha, f_novo, g_novo, n_fev + fev_a, n_gev + 1


def _interpolar_cubica(
    a: float, fa: float, dfa: float, b: float, fb: float, dfb: float
) -> Optional[float]:
    """
    Calcula o minimizador da interpolação cúbica de Hermite no intervalo [a, b].
    Retorna None caso o discriminante seja inválido ou degenerado.
    """
    if abs(b - a) < 1e-15:
        return None
    if not (np.isfinite(fa) and np.isfinite(fb) and np.isfinite(dfa) and np.isfinite(dfb)):
        return None
    d1 = dfa + dfb - 3.0 * (fa - fb) / (a - b)
    disc = d1 * d1 - dfa * dfb
    if disc < 0.0 or not np.isfinite(disc):
        return None
    d2 = np.sign(b - a) * np.sqrt(disc)
    denom = dfb - dfa + 2.0 * d2
    if abs(denom) < 1e-18 or not np.isfinite(denom):
        return None
    alpha_c = b - (b - a) * (dfb + d2 - d1) / denom
    return float(alpha_c) if np.isfinite(alpha_c) else None


def _interpolar_quadratica(a: float, fa: float, dfa: float, b: float, fb: float) -> Optional[float]:
    """Calcula o minimizador da interpolação quadrática usando (a, fa, dfa) e (b, fb)."""
    denom = 2.0 * (fb - fa - dfa * (b - a))
    if abs(denom) < 1e-18 or not np.isfinite(denom):
        return None
    alpha_q = a - dfa * ((b - a) ** 2) / denom
    return float(alpha_q) if np.isfinite(alpha_q) else None


def busca_linear_interpolacao_wolfe(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    d: np.ndarray,
    fx: float,
    gx: np.ndarray,
    c1: float = 1e-4,
    c2: float = 0.9,
    alpha_init: float = 1.0,
    alpha_max: float = 1e6,
    max_iter: int = 30,
) -> Tuple[float, float, np.ndarray, int, int]:
    """
    GrupoBM: Busca linear de Wolfe Forte com Interpolação Quadrática/Cúbica
    e salvaguarda de Bisseção (Nocedal & Wright, Algoritmos 3.5 e 3.6).
    """
    phi0 = float(fx)
    dphi0 = float(np.dot(gx, d))
    n_fev, n_gev = 0, 0

    if dphi0 >= 0.0:
        alpha, f_novo, fev_a = busca_linear_armijo(f, x, -gx, fx, gx)
        g_novo = grad(x + alpha * (-gx))
        return alpha, f_novo, g_novo, fev_a, 1

    def _zoom(
        a_lo: float,
        phi_lo: float,
        dphi_lo: float,
        a_hi: float,
        phi_hi: float,
        dphi_hi: Optional[float],
    ) -> Tuple[float, float, np.ndarray]:
        nonlocal n_fev, n_gev
        melhor_a, melhor_phi, melhor_g = a_lo, phi_lo, gx

        for _ in range(max_iter):
            lo_min, hi_max = min(a_lo, a_hi), max(a_lo, a_hi)
            largura = hi_max - lo_min
            if largura <= 1e-14 * max(1.0, hi_max):
                break

            # Tenta interpolação cúbica; se indisponível, quadrática; fallback: bisseção
            alpha_j: Optional[float] = None
            if dphi_hi is not None:
                alpha_j = _interpolar_cubica(a_lo, phi_lo, dphi_lo, a_hi, phi_hi, dphi_hi)
            if alpha_j is None:
                alpha_j = _interpolar_quadratica(a_lo, phi_lo, dphi_lo, a_hi, phi_hi)

            # Salvaguarda de margem interna (evita degeneração nos extremos)
            margem = 0.1 * largura
            if alpha_j is None or alpha_j <= lo_min + margem or alpha_j >= hi_max - margem:
                alpha_j = 0.5 * (a_lo + a_hi)

            x_j = x + alpha_j * d
            phi_j = float(f(x_j))
            n_fev += 1

            if (not np.isfinite(phi_j)) or (phi_j > phi0 + c1 * alpha_j * dphi0) or (phi_j >= phi_lo):
                a_hi, phi_hi, dphi_hi = alpha_j, phi_j, None
            else:
                g_j = grad(x_j)
                n_gev += 1
                dphi_j = float(np.dot(g_j, d))
                if phi_j < melhor_phi:
                    melhor_a, melhor_phi, melhor_g = alpha_j, phi_j, g_j

                if abs(dphi_j) <= -c2 * dphi0:
                    return alpha_j, phi_j, g_j
                if dphi_j * (a_hi - a_lo) >= 0.0:
                    a_hi, phi_hi, dphi_hi = a_lo, phi_lo, dphi_lo
                a_lo, phi_lo, dphi_lo = alpha_j, phi_j, dphi_j

        if melhor_a > 0.0:
            return melhor_a, melhor_phi, melhor_g
        x_end = x + a_lo * d
        phi_end = float(f(x_end))
        g_end = grad(x_end)
        n_fev += 1
        n_gev += 1
        return a_lo, phi_end, g_end

    alpha_prev = 0.0
    phi_prev = phi0
    dphi_prev = dphi0
    alpha = float(alpha_init)

    # Evita passos iniciais explosivos quando ||d|| é enorme sob penalidade alta
    norm_d = float(np.linalg.norm(d))
    if norm_d > 1e6:
        alpha = min(alpha, 1.0 / norm_d)

    for i in range(1, max_iter + 1):
        x_i = x + alpha * d
        phi_i = float(f(x_i))
        n_fev += 1

        if (not np.isfinite(phi_i)) or (phi_i > phi0 + c1 * alpha * dphi0) or (i > 1 and phi_i >= phi_prev):
            a_star, f_star, g_star = _zoom(alpha_prev, phi_prev, dphi_prev, alpha, phi_i, None)
            return a_star, f_star, g_star, n_fev, n_gev

        g_i = grad(x_i)
        n_gev += 1
        dphi_i = float(np.dot(g_i, d))

        if abs(dphi_i) <= -c2 * dphi0:
            return alpha, phi_i, g_i, n_fev, n_gev

        if dphi_i >= 0.0:
            a_star, f_star, g_star = _zoom(alpha, phi_i, dphi_i, alpha_prev, phi_prev, dphi_prev)
            return a_star, f_star, g_star, n_fev, n_gev

        alpha_prev, phi_prev, dphi_prev = alpha, phi_i, dphi_i
        alpha = min(2.0 * alpha, alpha_max)
        if alpha >= alpha_max:
            return alpha_prev, phi_prev, g_i, n_fev, n_gev

    # Fallback garantido via Armijo
    a_fb, f_fb, fev_fb = busca_linear_armijo(f, x, d, fx, gx)
    g_fb = grad(x + a_fb * d)
    return a_fb, f_fb, g_fb, n_fev + fev_fb, n_gev + 1


# ==============================================================================
# MÉTODOS DE OTIMIZAÇÃO IRRESTRITA (RESOLVEDORES INTERNOS)
# ==============================================================================

def metodo_bfgs(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    tol_grad: float = 1e-7,
    max_iter: int = 500,
    busca_linear: str = "interpolacao",
) -> Dict[str, object]:
    """
    Método Quase-Newton BFGS com atualização da Hessiana inversa H_k,
    escalonamento inicial de Nocedal & Wright e busca linear configurável
    ('interpolacao', 'bissecao' ou 'armijo').
    """
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    fx = float(f(x))
    gx = np.asarray(grad(x), dtype=float)
    n_fev, n_gev = 1, 1

    H = np.eye(n, dtype=float)
    I = np.eye(n, dtype=float)
    status = "Limite de iterações internas atingido"

    for k in range(max_iter):
        norm_g = float(np.linalg.norm(gx))
        if norm_g <= tol_grad:
            return {
                "x": x,
                "fun": fx,
                "grad": gx,
                "norm_grad": norm_g,
                "nit": k,
                "nfev": n_fev,
                "ngev": n_gev,
                "sucesso": True,
                "status": "Convergiu (||g|| <= tol)",
            }

        d = -H @ gx
        slope = float(np.dot(gx, d))
        if (not np.isfinite(slope)) or slope >= -1e-14 * norm_g * float(np.linalg.norm(d)):
            H = np.eye(n, dtype=float)
            d = -gx

        if busca_linear == "interpolacao":
            alpha, f_novo, g_novo, fev_ls, gev_ls = busca_linear_interpolacao_wolfe(
                f, grad, x, d, fx, gx, c1=1e-4, c2=0.9
            )
            n_fev += fev_ls
            n_gev += gev_ls
        elif busca_linear == "bissecao":
            alpha, f_novo, g_novo, fev_ls, gev_ls = busca_linear_wolfe_bissecao(
                f, grad, x, d, fx, gx, c1=1e-4, c2=0.9
            )
            n_fev += fev_ls
            n_gev += gev_ls
        elif busca_linear == "armijo":
            alpha, f_novo, fev_ls = busca_linear_armijo(f, x, d, fx, gx)
            g_novo = np.asarray(grad(x + alpha * d), dtype=float)
            n_fev += fev_ls
            n_gev += 1
        else:
            raise ValueError(f"Busca linear desconhecida: {busca_linear}")

        x_novo = x + alpha * d
        s = x_novo - x
        y = g_novo - gx

        norm_s = float(np.linalg.norm(s))
        norm_y = float(np.linalg.norm(y))
        sy = float(np.dot(s, y))

        # Critério de estagnação numérica (típico sob mal-condicionamento extremo kappa > 10^8)
        if norm_s <= 1e-15 * max(1.0, float(np.linalg.norm(x))):
            if np.allclose(H, I):
                status = "Estagnação numérica (passo mínimo atingido)"
                x, fx, gx = x_novo, f_novo, g_novo
                break
            H = np.eye(n, dtype=float)
            x, fx, gx = x_novo, f_novo, g_novo
            continue

        # Atualização BFGS somente quando condição de curvatura s^T y > 0 é respeitada
        if sy > 1e-12 * norm_s * norm_y and np.isfinite(sy):
            if k == 0:
                # Escalonamento inicial recomendado por Nocedal & Wright (Eq. 6.20)
                yy = float(np.dot(y, y))
                if yy > 1e-24:
                    H = (sy / yy) * I
            rho = 1.0 / sy
            V = I - rho * np.outer(s, y)
            H = V @ H @ V.T + rho * np.outer(s, s)
            # Garante simetria numérica
            H = 0.5 * (H + H.T)

        x, fx, gx = x_novo, f_novo, g_novo

    norm_g = float(np.linalg.norm(gx))
    return {
        "x": x,
        "fun": fx,
        "grad": gx,
        "norm_grad": norm_g,
        "nit": k + 1 if max_iter > 0 else 0,
        "nfev": n_fev,
        "ngev": n_gev,
        "sucesso": norm_g <= tol_grad,
        "status": status if norm_g > tol_grad else "Convergiu (||g|| <= tol)",
    }


def metodo_sr1_salvaguarda(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    tol_grad: float = 1e-7,
    max_iter: int = 500,
    r: float = 1e-8,
) -> Dict[str, object]:
    """
    Quase-Newton SR1 com salvaguarda reaproveitado da Atividade 2,
    adaptado à interface de subproblema irrestrito do Projeto 3.
    """
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    fx = float(f(x))
    gx = np.asarray(grad(x), dtype=float)
    n_fev, n_gev = 1, 1
    B = np.eye(n, dtype=float)
    status = "Limite de iterações internas atingido"

    for k in range(max_iter):
        norm_g = float(np.linalg.norm(gx))
        if norm_g <= tol_grad:
            return {
                "x": x,
                "fun": fx,
                "grad": gx,
                "norm_grad": norm_g,
                "nit": k,
                "nfev": n_fev,
                "ngev": n_gev,
                "sucesso": True,
                "status": "Convergiu (||g|| <= tol)",
            }

        try:
            d = np.linalg.solve(B, -gx)
        except np.linalg.LinAlgError:
            B = np.eye(n, dtype=float)
            d = -gx

        norm_d = float(np.linalg.norm(d))
        if (not np.isfinite(norm_d)) or float(np.dot(gx, d)) >= -1e-10 * norm_g * norm_d:
            B = np.eye(n, dtype=float)
            d = -gx

        alpha, f_novo, fev_ls = busca_linear_armijo(f, x, d, fx, gx, alpha_init=1.0)
        n_fev += fev_ls
        x_novo = x + alpha * d
        g_novo = np.asarray(grad(x_novo), dtype=float)
        n_gev += 1

        s = x_novo - x
        y = g_novo - gx
        norm_s = float(np.linalg.norm(s))
        if norm_s <= 1e-15 * max(1.0, float(np.linalg.norm(x))):
            status = "Estagnação numérica (passo mínimo atingido)"
            x, fx, gx = x_novo, f_novo, g_novo
            break

        residuo = y - B @ s
        denom = float(np.dot(s, residuo))
        norm_res = float(np.linalg.norm(residuo))
        if abs(denom) >= r * norm_s * norm_res and norm_s > 1e-14 and norm_res > 1e-14:
            B = B + np.outer(residuo, residuo) / denom

        x, fx, gx = x_novo, f_novo, g_novo

    norm_g = float(np.linalg.norm(gx))
    return {
        "x": x,
        "fun": fx,
        "grad": gx,
        "norm_grad": norm_g,
        "nit": k + 1 if max_iter > 0 else 0,
        "nfev": n_fev,
        "ngev": n_gev,
        "sucesso": norm_g <= tol_grad,
        "status": status if norm_g > tol_grad else "Convergiu (||g|| <= tol)",
    }


def resolver_subproblema_irrestrito(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    subsolver: str = "bfgs_proprio",
    tol_grad: float = 1e-7,
    max_iter: int = 500,
    busca_linear: str = "interpolacao",
) -> Dict[str, object]:
    """
    Interface unificada para resolver o subproblema irrestrito interno.

    Parâmetros
    ----------
    subsolver : {'bfgs_proprio', 'scipy_bfgs', 'sr1'}
        Algoritmo de minimização irrestrita a utilizar no laço interno.
    busca_linear : {'interpolacao', 'bissecao', 'armijo'}
        Estratégia 1D utilizada quando subsolver == 'bfgs_proprio'.
    """
    if subsolver == "bfgs_proprio":
        return metodo_bfgs(
            f, grad, x0, tol_grad=tol_grad, max_iter=max_iter, busca_linear=busca_linear
        )
    if subsolver == "sr1":
        return metodo_sr1_salvaguarda(f, grad, x0, tol_grad=tol_grad, max_iter=max_iter)
    if subsolver == "scipy_bfgs":
        res = minimize(
            f,
            np.asarray(x0, dtype=float),
            method="BFGS",
            jac=grad,
            options={"gtol": tol_grad, "maxiter": max_iter},
        )
        gx = np.asarray(grad(res.x), dtype=float)
        return {
            "x": np.asarray(res.x, dtype=float),
            "fun": float(res.fun),
            "grad": gx,
            "norm_grad": float(np.linalg.norm(gx)),
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "ngev": int(res.njev),
            "sucesso": bool(res.success),
            "status": str(res.message),
        }
    raise ValueError(f"Subsolver desconhecido: {subsolver}")
