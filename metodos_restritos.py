"""
metodos_restritos.py
====================
Implementação dos 3 métodos exigidos no 3º Projeto Computacional de PNL (UFC):

1. Método da Penalidade Quadrática Exterior (Seção 4.1, Eqs. 1-2),
   com suporte aos 3 regimes de atualização (gamma = 2, 10, 50) e mu_0 = 1.0.
2. Método do Lagrangeano Aumentado de Hestenes-Powell / Powell-Rockafellar
   (Seção 4.2, Eqs. 3-5), com atualização adaptativa de rho_k e multiplicadores.
3. Solver Profissional de Referência (Seção 4.3): scipy.optimize.minimize
   com 'SLSQP' e validação cruzada com 'trust-constr'.

Todos os métodos registram a sequência completa {x_k}, resíduo de viabilidade
r(x_k) (Eq. 6), norma do gradiente Lagrangeano ||grad_x L||, parâmetros de
penalidade, condicionamento espectral kappa(nabla^2 P) / kappa(nabla^2 L_A)
e contadores computacionais.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import NonlinearConstraint, minimize

from buscas_e_irrestritos import resolver_subproblema_irrestrito
from problemas_restritos import ProblemaRestrito


# ==============================================================================
# Utilitários de Análise Espectral e Multiplicadores KKT
# ==============================================================================

def calcular_condicionamento(H: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Calcula o número de condicionamento espectral de uma matriz simétrica H:
        kappa(H) = max_i |lambda_i| / min_i |lambda_i|

    Retorna (kappa, lambda_max_abs, lambda_min_abs, lambda_min_sinal).
    """
    H_sim = 0.5 * (H + H.T)
    if not np.all(np.isfinite(H_sim)):
        return float("inf"), float("nan"), float("nan"), float("nan")
    eigvals = np.linalg.eigvalsh(H_sim)
    abs_eigs = np.abs(eigvals)
    lmax = float(np.max(abs_eigs))
    lmin = float(np.min(abs_eigs))
    lmin_signed = float(np.min(eigvals))
    kappa = float(lmax / lmin) if lmin > 1e-15 else float("inf")
    return kappa, lmax, lmin, lmin_signed


def _estimar_multiplicadores_kkt_ativos(
    prob: ProblemaRestrito, x: np.ndarray, tol_ativo: float = 1e-4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estima os multiplicadores KKT (lam, mu) via mínimos quadrados no conjunto ativo
    em x, utilizado para reportar ||grad_x L|| do solver SLSQP de forma homogênea.
    """
    grad_f = prob.grad_f(x)
    l = prob.n_igualdades
    m = prob.n_desigualdades
    lam = np.zeros(l, dtype=float)
    mu = np.zeros(m, dtype=float)

    colunas = []
    mapa_tipo: List[Tuple[str, int]] = []

    if l > 0:
        Jh = prob.jac_h(x)
        for j in range(l):
            colunas.append(Jh[j])
            mapa_tipo.append(("h", j))

    if m > 0:
        gv = prob.g(x)
        Jg = prob.jac_g(x)
        for i in range(m):
            if gv[i] >= -tol_ativo:
                colunas.append(Jg[i])
                mapa_tipo.append(("g", i))

    if not colunas:
        return lam, mu

    A = np.column_stack(colunas)
    sol, *_ = np.linalg.lstsq(A, -grad_f, rcond=None)
    for idx, (tipo, pos) in enumerate(mapa_tipo):
        if tipo == "h":
            lam[pos] = float(sol[idx])
        else:
            mu[pos] = max(0.0, float(sol[idx]))

    return lam, mu


# ==============================================================================
# MÉTODO 1: PENALIDADE QUADRÁTICA EXTERIOR (SEÇÃO 4.1)
# ==============================================================================

def _construir_funcoes_penalidade(prob: ProblemaRestrito, mu_pen: float):
    """Retorna (P, grad_P, hess_P) analíticas para o parâmetro de penalidade mu_pen."""

    def P(x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        val = prob.f(x)
        soma_pen = 0.0
        if prob.n_igualdades > 0:
            hv = prob.h(x)
            soma_pen += float(np.dot(hv, hv))
        if prob.n_desigualdades > 0:
            gv_pos = np.maximum(0.0, prob.g(x))
            soma_pen += float(np.dot(gv_pos, gv_pos))
        return float(val + 0.5 * mu_pen * soma_pen)

    def grad_P(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        grad = prob.grad_f(x).copy()
        if prob.n_igualdades > 0:
            hv = prob.h(x)
            Jh = prob.jac_h(x)
            grad = grad + mu_pen * (Jh.T @ hv)
        if prob.n_desigualdades > 0:
            gv = prob.g(x)
            gv_pos = np.maximum(0.0, gv)
            Jg = prob.jac_g(x)
            grad = grad + mu_pen * (Jg.T @ gv_pos)
        return grad

    def hess_P(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        H = prob.hess_f(x).copy()
        if prob.n_igualdades > 0:
            hv = prob.h(x)
            Jh = prob.jac_h(x)
            Hh = prob.hess_h(x)
            for j in range(prob.n_igualdades):
                H = H + mu_pen * (np.outer(Jh[j], Jh[j]) + hv[j] * Hh[j])
        if prob.n_desigualdades > 0:
            gv = prob.g(x)
            Jg = prob.jac_g(x)
            Hg = prob.hess_g(x)
            for i in range(prob.n_desigualdades):
                if gv[i] > 0.0:
                    H = H + mu_pen * (np.outer(Jg[i], Jg[i]) + gv[i] * Hg[i])
        return H

    return P, grad_P, hess_P


def metodo_penalidade_exterior(
    prob: ProblemaRestrito,
    x0: np.ndarray,
    gamma: float = 10.0,
    mu0: float = 1.0,
    tol_viol: float = 1e-5,
    tol_grad: float = 1e-4,
    max_iter_ext: int = 35,
    subsolver: str = "bfgs_proprio",
    busca_linear: str = "interpolacao",
    tol_interna: float = 1e-7,
    max_iter_int: int = 500,
    mu_max: float = 1e14,
) -> Dict[str, Any]:
    """
    Método da Penalidade Quadrática Exterior:
        P(x; mu_k) = f(x) + (mu_k / 2) * (sum h_j(x)^2 + sum max(0, g_i(x))^2)
        mu_{k+1} = gamma * mu_k,  com mu_0 = 1.0.

    Encerra quando r(x_k) <= 1e-5 e ||grad_x L(x_k, lam_k, mu_k)|| <= 1e-4
    (ou k >= 35 laços externos).
    """
    t0 = time.perf_counter()
    x = np.asarray(x0, dtype=float).copy()
    mu_pen = float(mu0)

    total_nit_int = 0
    total_nfev = 0
    total_ngev = 0

    # Registro do estado inicial (k = 0)
    P0, grad_P0, hess_P0 = _construir_funcoes_penalidade(prob, mu_pen)
    r0 = prob.violacao(x)
    lam0 = mu_pen * prob.h(x) if prob.n_igualdades > 0 else np.empty(0)
    mu_mult0 = mu_pen * np.maximum(0.0, prob.g(x)) if prob.n_desigualdades > 0 else np.empty(0)
    grad_L0 = float(np.linalg.norm(prob.grad_lagrangeano(x, lam0, mu_mult0)))
    kappa0, lmax0, lmin0, lmin_s0 = calcular_condicionamento(hess_P0(x))

    historico: List[Dict[str, Any]] = [
        {
            "k": 0,
            "x": x.copy(),
            "f": prob.f(x),
            "r": r0,
            "norm_grad_L": grad_L0,
            "param_pen": mu_pen,
            "kappa": kappa0,
            "lambda_max": lmax0,
            "lambda_min": lmin0,
            "lambda_min_sinal": lmin_s0,
            "lam": lam0.copy(),
            "mu_mult": mu_mult0.copy(),
            "nit_int": 0,
            "nfev_int": 0,
            "ngev_int": 0,
        }
    ]

    convergiu = False
    status = f"Limite de laços externos atingido (k = {max_iter_ext})"
    lam_est = lam0
    mu_est = mu_mult0

    for k in range(1, max_iter_ext + 1):
        P_k, grad_P_k, hess_P_k = _construir_funcoes_penalidade(prob, mu_pen)

        res_int = resolver_subproblema_irrestrito(
            P_k,
            grad_P_k,
            x,
            subsolver=subsolver,
            tol_grad=tol_interna,
            max_iter=max_iter_int,
            busca_linear=busca_linear,
        )

        x = np.asarray(res_int["x"], dtype=float)
        total_nit_int += int(res_int["nit"])
        total_nfev += int(res_int["nfev"])
        total_ngev += int(res_int["ngev"])

        # Estimadores implícitos dos multiplicadores de Lagrange (Nocedal & Wright, Teo. 17.1)
        lam_est = mu_pen * prob.h(x) if prob.n_igualdades > 0 else np.empty(0)
        mu_est = mu_pen * np.maximum(0.0, prob.g(x)) if prob.n_desigualdades > 0 else np.empty(0)

        r_k = prob.violacao(x)
        grad_L_k = float(np.linalg.norm(prob.grad_lagrangeano(x, lam_est, mu_est)))
        kappa_k, lmax_k, lmin_k, lmin_sk = calcular_condicionamento(hess_P_k(x))

        historico.append(
            {
                "k": k,
                "x": x.copy(),
                "f": prob.f(x),
                "r": r_k,
                "norm_grad_L": grad_L_k,
                "param_pen": mu_pen,
                "kappa": kappa_k,
                "lambda_max": lmax_k,
                "lambda_min": lmin_k,
                "lambda_min_sinal": lmin_sk,
                "lam": lam_est.copy(),
                "mu_mult": mu_est.copy(),
                "nit_int": int(res_int["nit"]),
                "nfev_int": int(res_int["nfev"]),
                "ngev_int": int(res_int["ngev"]),
            }
        )

        if r_k <= tol_viol and grad_L_k <= tol_grad:
            convergiu = True
            status = "Convergiu (r <= 1e-5 e ||grad_L|| <= 1e-4)"
            break

        if mu_pen * gamma > mu_max:
            status = f"Parada por limite numérico de penalidade (mu > {mu_max:.0e})"
            break

        mu_pen *= gamma

    tempo_s = time.perf_counter() - t0
    ultimo = historico[-1]

    return {
        "metodo": f"Penalidade (gamma={int(gamma) if float(gamma).is_integer() else gamma})",
        "tipo": "penalidade",
        "gamma": gamma,
        "subsolver": subsolver,
        "busca_linear": busca_linear,
        "x_final": ultimo["x"].copy(),
        "f_final": float(ultimo["f"]),
        "r_final": float(ultimo["r"]),
        "norm_grad_L_final": float(ultimo["norm_grad_L"]),
        "kappa_final": float(ultimo["kappa"]),
        "param_pen_final": float(ultimo["param_pen"]),
        "lam_final": lam_est.copy(),
        "mu_mult_final": mu_est.copy(),
        "iter_ext": int(ultimo["k"]),
        "iter_int_total": total_nit_int,
        "nfev_total": total_nfev,
        "ngev_total": total_ngev,
        "tempo_s": tempo_s,
        "convergiu": convergiu,
        "status": status,
        "historico": historico,
    }


# ==============================================================================
# MÉTODO 2: LAGRANGEANO AUMENTADO - HESTENES-POWELL / POWELL-ROCKAFELLAR (SEÇÃO 4.2)
# ==============================================================================

def _construir_funcoes_lagrangeano_aumentado(
    prob: ProblemaRestrito,
    lam_k: np.ndarray,
    mu_k: np.ndarray,
    rho_k: float,
):
    """Retorna (L_A, grad_L_A, hess_L_A) analíticas conforme Equação (3) do enunciado."""

    def L_A(x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        val = prob.f(x)
        if prob.n_igualdades > 0:
            hv = prob.h(x)
            val += float(np.dot(lam_k, hv)) + 0.5 * rho_k * float(np.dot(hv, hv))
        if prob.n_desigualdades > 0:
            gv = prob.g(x)
            termo = np.maximum(0.0, mu_k + rho_k * gv)
            val += (0.5 / rho_k) * float(np.sum(termo ** 2 - mu_k ** 2))
        return float(val)

    def grad_L_A(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        grad = prob.grad_f(x).copy()
        if prob.n_igualdades > 0:
            hv = prob.h(x)
            Jh = prob.jac_h(x)
            grad = grad + Jh.T @ (lam_k + rho_k * hv)
        if prob.n_desigualdades > 0:
            gv = prob.g(x)
            Jg = prob.jac_g(x)
            mult_efetivo = np.maximum(0.0, mu_k + rho_k * gv)
            grad = grad + Jg.T @ mult_efetivo
        return grad

    def hess_L_A(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        H = prob.hess_f(x).copy()
        if prob.n_igualdades > 0:
            hv = prob.h(x)
            Jh = prob.jac_h(x)
            Hh = prob.hess_h(x)
            for j in range(prob.n_igualdades):
                peso_j = lam_k[j] + rho_k * hv[j]
                H = H + peso_j * Hh[j] + rho_k * np.outer(Jh[j], Jh[j])
        if prob.n_desigualdades > 0:
            gv = prob.g(x)
            Jg = prob.jac_g(x)
            Hg = prob.hess_g(x)
            for i in range(prob.n_desigualdades):
                termo_i = mu_k[i] + rho_k * gv[i]
                if termo_i > 0.0:
                    H = H + termo_i * Hg[i] + rho_k * np.outer(Jg[i], Jg[i])
        return H

    return L_A, grad_L_A, hess_L_A


def metodo_lagrangeano_aumentado(
    prob: ProblemaRestrito,
    x0: np.ndarray,
    rho0: float = 1.0,
    fator_rho: float = 10.0,
    reducao_min: float = 0.25,
    tol_viol: float = 1e-5,
    tol_grad: float = 1e-4,
    max_iter_ext: int = 35,
    subsolver: str = "bfgs_proprio",
    busca_linear: str = "interpolacao",
    tol_interna: float = 1e-7,
    max_iter_int: int = 500,
    rho_max: float = 1e12,
) -> Dict[str, Any]:
    """
    Método do Lagrangeano Aumentado (Hestenes-Powell / Powell-Rockafellar):
    - Atualização de multiplicadores (Eqs. 4-5):
        lam^{(k+1)} = lam^{(k)} + rho_k * h(x_{k+1})
        mu^{(k+1)}  = max(0, mu^{(k)} + rho_k * g(x_{k+1}))
    - Atualização de penalidade:
        Se r(x_{k+1}) > 0.25 * r(x_k): rho_{k+1} = 10 * rho_k
        Caso contrário:               rho_{k+1} = rho_k
    """
    t0 = time.perf_counter()
    x = np.asarray(x0, dtype=float).copy()
    lam = np.zeros(prob.n_igualdades, dtype=float)
    mu_mult = np.zeros(prob.n_desigualdades, dtype=float)
    rho = float(rho0)

    total_nit_int = 0
    total_nfev = 0
    total_ngev = 0

    _, _, hess_LA0 = _construir_funcoes_lagrangeano_aumentado(prob, lam, mu_mult, rho)
    r_prev = prob.violacao(x)
    grad_L0 = float(np.linalg.norm(prob.grad_lagrangeano(x, lam, mu_mult)))
    kappa0, lmax0, lmin0, lmin_s0 = calcular_condicionamento(hess_LA0(x))

    historico: List[Dict[str, Any]] = [
        {
            "k": 0,
            "x": x.copy(),
            "f": prob.f(x),
            "r": r_prev,
            "norm_grad_L": grad_L0,
            "param_pen": rho,
            "kappa": kappa0,
            "lambda_max": lmax0,
            "lambda_min": lmin0,
            "lambda_min_sinal": lmin_s0,
            "lam": lam.copy(),
            "mu_mult": mu_mult.copy(),
            "compl_slack": 0.0,
            "nit_int": 0,
            "nfev_int": 0,
            "ngev_int": 0,
        }
    ]

    convergiu = False
    status = f"Limite de laços externos atingido (k = {max_iter_ext})"

    for k in range(1, max_iter_ext + 1):
        L_A_k, grad_LA_k, hess_LA_k = _construir_funcoes_lagrangeano_aumentado(
            prob, lam, mu_mult, rho
        )

        res_int = resolver_subproblema_irrestrito(
            L_A_k,
            grad_LA_k,
            x,
            subsolver=subsolver,
            tol_grad=tol_interna,
            max_iter=max_iter_int,
            busca_linear=busca_linear,
        )

        x = np.asarray(res_int["x"], dtype=float)
        total_nit_int += int(res_int["nit"])
        total_nfev += int(res_int["nfev"])
        total_ngev += int(res_int["ngev"])

        # Condicionamento da Hessiana do subproblema resolvido no laço k
        kappa_k, lmax_k, lmin_k, lmin_sk = calcular_condicionamento(hess_LA_k(x))

        # Atualização explícita dos multiplicadores (Equações 4 e 5)
        if prob.n_igualdades > 0:
            lam = lam + rho * prob.h(x)
        if prob.n_desigualdades > 0:
            gv = prob.g(x)
            mu_mult = np.maximum(0.0, mu_mult + rho * gv)
            compl_slack = float(np.max(np.abs(mu_mult * gv)))
        else:
            compl_slack = 0.0

        r_k = prob.violacao(x)
        grad_L_k = float(np.linalg.norm(prob.grad_lagrangeano(x, lam, mu_mult)))

        historico.append(
            {
                "k": k,
                "x": x.copy(),
                "f": prob.f(x),
                "r": r_k,
                "norm_grad_L": grad_L_k,
                "param_pen": rho,
                "kappa": kappa_k,
                "lambda_max": lmax_k,
                "lambda_min": lmin_k,
                "lambda_min_sinal": lmin_sk,
                "lam": lam.copy(),
                "mu_mult": mu_mult.copy(),
                "compl_slack": compl_slack,
                "nit_int": int(res_int["nit"]),
                "nfev_int": int(res_int["nfev"]),
                "ngev_int": int(res_int["ngev"]),
            }
        )

        if r_k <= tol_viol and grad_L_k <= tol_grad:
            convergiu = True
            status = "Convergiu (r <= 1e-5 e ||grad_L|| <= 1e-4)"
            break

        # Regra de atualização de rho_k: se não reduziu ao menos 75% (r_k > 0.25 * r_prev)
        if r_k > reducao_min * r_prev:
            rho = min(rho * fator_rho, rho_max)

        r_prev = r_k

    tempo_s = time.perf_counter() - t0
    ultimo = historico[-1]

    return {
        "metodo": "Lagrangeano Aumentado",
        "tipo": "lagrangeano_aumentado",
        "gamma": None,
        "subsolver": subsolver,
        "busca_linear": busca_linear,
        "x_final": ultimo["x"].copy(),
        "f_final": float(ultimo["f"]),
        "r_final": float(ultimo["r"]),
        "norm_grad_L_final": float(ultimo["norm_grad_L"]),
        "kappa_final": float(ultimo["kappa"]),
        "param_pen_final": float(ultimo["param_pen"]),
        "lam_final": lam.copy(),
        "mu_mult_final": mu_mult.copy(),
        "iter_ext": int(ultimo["k"]),
        "iter_int_total": total_nit_int,
        "nfev_total": total_nfev,
        "ngev_total": total_ngev,
        "tempo_s": tempo_s,
        "convergiu": convergiu,
        "status": status,
        "historico": historico,
    }


# ==============================================================================
# MÉTODO 3: SOLVER PROFISSIONAL (SCIPY SLSQP E TRUST-CONSTR - SEÇÃO 4.3)
# ==============================================================================

def metodo_solver_profissional(
    prob: ProblemaRestrito,
    x0: np.ndarray,
    solver: str = "SLSQP",
    max_iter: int = 500,
) -> Dict[str, Any]:
    """
    Executa solver profissional de otimização restrita do SciPy ('SLSQP' ou 'trust-constr')
    para validação e benchmarking dos métodos implementados.
    """
    t0 = time.perf_counter()
    x0_arr = np.asarray(x0, dtype=float).copy()
    trajetoria: List[np.ndarray] = [x0_arr.copy()]

    if solver == "SLSQP":
        restricoes = []
        if prob.n_igualdades > 0:
            restricoes.append({"type": "eq", "fun": prob.h, "jac": prob.jac_h})
        if prob.n_desigualdades > 0:
            # Convenção do SLSQP: c(x) >= 0 <=> -g(x) >= 0
            restricoes.append(
                {
                    "type": "ineq",
                    "fun": lambda x: -prob.g(x),
                    "jac": lambda x: -prob.jac_g(x),
                }
            )

        def _cb(xk: np.ndarray) -> None:
            trajetoria.append(np.asarray(xk, dtype=float).copy())

        res = minimize(
            prob.f,
            x0_arr,
            method="SLSQP",
            jac=prob.grad_f,
            constraints=restricoes,
            callback=_cb,
            options={"ftol": 1e-12, "maxiter": max_iter},
        )
        x_star = np.asarray(res.x, dtype=float)
        lam_est, mu_est = _estimar_multiplicadores_kkt_ativos(prob, x_star)

    elif solver == "trust-constr":
        restricoes_tc = []
        if prob.n_igualdades > 0:
            def _hess_h_comb(x: np.ndarray, v: np.ndarray) -> np.ndarray:
                Hh = prob.hess_h(x)
                return sum(v[j] * Hh[j] for j in range(prob.n_igualdades))

            restricoes_tc.append(
                NonlinearConstraint(
                    prob.h,
                    np.zeros(prob.n_igualdades),
                    np.zeros(prob.n_igualdades),
                    jac=prob.jac_h,
                    hess=_hess_h_comb,
                )
            )
        if prob.n_desigualdades > 0:
            def _hess_g_comb(x: np.ndarray, v: np.ndarray) -> np.ndarray:
                Hg = prob.hess_g(x)
                return sum(v[i] * Hg[i] for i in range(prob.n_desigualdades))

            restricoes_tc.append(
                NonlinearConstraint(
                    prob.g,
                    np.full(prob.n_desigualdades, -np.inf),
                    np.zeros(prob.n_desigualdades),
                    jac=prob.jac_g,
                    hess=_hess_g_comb,
                )
            )

        def _cb_tc(xk: np.ndarray, _state: Any) -> bool:
            trajetoria.append(np.asarray(xk, dtype=float).copy())
            return False

        res = minimize(
            prob.f,
            x0_arr,
            method="trust-constr",
            jac=prob.grad_f,
            hess=prob.hess_f,
            constraints=restricoes_tc,
            callback=_cb_tc,
            options={"gtol": 1e-10, "xtol": 1e-12, "maxiter": max_iter},
        )
        x_star = np.asarray(res.x, dtype=float)
        # Extrai multiplicadores duais diretamente do trust-constr
        idx_v = 0
        if prob.n_igualdades > 0:
            lam_est = np.asarray(res.v[idx_v], dtype=float)
            idx_v += 1
        else:
            lam_est = np.empty(0, dtype=float)
        if prob.n_desigualdades > 0:
            mu_est = np.maximum(0.0, np.asarray(res.v[idx_v], dtype=float))
        else:
            mu_est = np.empty(0, dtype=float)
    else:
        raise ValueError(f"Solver profissional desconhecido: {solver}")

    tempo_s = time.perf_counter() - t0
    r_final = prob.violacao(x_star)
    grad_L_final = float(np.linalg.norm(prob.grad_lagrangeano(x_star, lam_est, mu_est)))

    historico = [
        {"k": idx, "x": pt.copy(), "f": prob.f(pt), "r": prob.violacao(pt)}
        for idx, pt in enumerate(trajetoria)
    ]

    return {
        "metodo": f"SciPy {solver}",
        "tipo": "solver_profissional",
        "solver": solver,
        "gamma": None,
        "x_final": x_star,
        "f_final": prob.f(x_star),
        "r_final": r_final,
        "norm_grad_L_final": grad_L_final,
        "kappa_final": float("nan"),
        "param_pen_final": float("nan"),
        "lam_final": lam_est,
        "mu_mult_final": mu_est,
        "iter_ext": int(res.nit),
        "iter_int_total": int(res.nit),
        "nfev_total": int(res.nfev),
        "ngev_total": int(getattr(res, "njev", 0)),
        "tempo_s": tempo_s,
        "convergiu": bool(res.success and r_final <= 1e-5),
        "status": str(res.message),
        "historico": historico,
    }
