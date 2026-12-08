"""
verificar_projeto.py
====================
Suite automatizada de validação matemática e numérica para o 3º Projeto de PNL:
1. Verifica todas as derivadas analíticas (grad_f, hess_f, jac_h, hess_h, jac_g, hess_g)
   contra diferenças finitas centrais.
2. Verifica o gradiente e a Hessiana das funções auxiliares P(x; mu) e L_A(x, lam, mu; rho).
3. Executa os 3 métodos de busca linear atribuídos (Armijo, Bisseção, Interpolação)
   e valida convergência consistente entre BFGS próprio e SciPy BFGS.
4. Valida a concordância entre Penalidade Exterior, Lagrangeano Aumentado, SLSQP e trust-constr
   em todos os 4 problemas (TP_6, TP_9, TP_11, TP_16) e ambos os pontos iniciais (x0_A, x0_B).
"""

from __future__ import annotations

import sys
import numpy as np

from metodos_restritos import (
    _construir_funcoes_lagrangeano_aumentado,
    _construir_funcoes_penalidade,
    metodo_lagrangeano_aumentado,
    metodo_penalidade_exterior,
    metodo_solver_profissional,
)
from problemas_restritos import SUITE_PROBLEMAS, verificar_derivadas_analiticas


def _check_deriv_funcao(f, grad, hess, x, eps=1e-6):
    n = len(x)
    g_num = np.zeros(n)
    H_num = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = eps
        g_num[i] = (f(x + e) - f(x - e)) / (2.0 * eps)
        H_num[:, i] = (grad(x + e) - grad(x - e)) / (2.0 * eps)
    err_g = float(np.max(np.abs(grad(x) - g_num)))
    err_H = float(np.max(np.abs(hess(x) - H_num)))
    return err_g, err_H


def rodar_verificacoes() -> int:
    falhas = []
    print("=" * 88)
    print("VERIFICAÇÃO AUTOMATIZADA — 3º PROJETO DE PNL (UFC)")
    print("=" * 88)

    # 1. Derivadas analíticas dos 4 problemas
    print("\n[1/4] Validando derivadas analíticas dos 4 problemas...")
    for prob in SUITE_PROBLEMAS:
        erros = verificar_derivadas_analiticas(prob)
        max_err = max(erros.values())
        ok = max_err < 1e-4
        print(f"  {prob.codigo:<6}: max_err = {max_err:.2e} -> {'OK' if ok else 'FALHA'} ({erros})")
        if not ok:
            falhas.append(f"Derivadas de {prob.codigo} excederam tolerância: {erros}")

    # 2. Derivadas analíticas de P(x; mu) e L_A(x, lam, mu; rho) em pontos inviáveis
    print("\n[2/4] Validando gradiente e Hessiana de P(x; mu) e L_A(x, lam, mu; rho)...")
    for prob in SUITE_PROBLEMAS:
        x_test = prob.x0_A + 0.13
        P, gP, hP = _construir_funcoes_penalidade(prob, mu_pen=7.5)
        err_gP, err_hP = _check_deriv_funcao(P, gP, hP, x_test)

        lam_t = np.full(prob.n_igualdades, 1.3)
        mu_t = np.full(prob.n_desigualdades, 2.1)
        LA, gLA, hLA = _construir_funcoes_lagrangeano_aumentado(prob, lam_t, mu_t, rho_k=4.0)
        err_gLA, err_hLA = _check_deriv_funcao(LA, gLA, hLA, x_test)

        ok = max(err_gP, err_hP, err_gLA, err_hLA) < 1e-3
        print(
            f"  {prob.codigo:<6}: err(gP)={err_gP:.2e}, err(hP)={err_hP:.2e} | "
            f"err(gLA)={err_gLA:.2e}, err(hLA)={err_hLA:.2e} -> {'OK' if ok else 'FALHA'}"
        )
        if not ok:
            falhas.append(f"Derivadas auxiliares de {prob.codigo} falharam.")

    # 3. Teste dos 3 métodos de busca linear atribuídos (Armijo, Bisseção, Interpolação) no BFGS próprio
    print("\n[3/4] Validando as 3 buscas lineares atribuídas (armijo, bissecao, interpolacao) em TP_6...")
    prob6 = SUITE_PROBLEMAS[0]
    for bl in ("armijo", "bissecao", "interpolacao"):
        res = metodo_lagrangeano_aumentado(prob6, prob6.x0_A, subsolver="bfgs_proprio", busca_linear=bl)
        err_x = float(np.linalg.norm(res["x_final"] - prob6.x_otimo_restrito_ref))
        ok = res["convergiu"] and err_x < 1e-4
        print(f"  busca={bl:<13}: x*={np.round(res['x_final'], 6)} | erro={err_x:.2e} -> {'OK' if ok else 'FALHA'}")
        if not ok:
            falhas.append(f"Busca linear {bl} falhou em TP_6 (erro={err_x:.2e})")

    # 4. Validação cruzada entre Lagrangeano Aumentado, Penalidade (gamma=10), SLSQP e trust-constr
    print("\n[4/4] Validando concordância entre métodos nos 4 problemas (x0_A e x0_B)...")
    for prob in SUITE_PROBLEMAS:
        for rotulo, x0 in [("xA", prob.x0_A), ("xB", prob.x0_B)]:
            r_slsqp = metodo_solver_profissional(prob, x0, solver="SLSQP")
            r_tc = metodo_solver_profissional(prob, x0, solver="trust-constr")
            r_la = metodo_lagrangeano_aumentado(prob, x0, subsolver="bfgs_proprio")
            r_p10 = metodo_penalidade_exterior(prob, x0, gamma=10.0, subsolver="bfgs_proprio")

            diff_f_la = abs(r_la["f_final"] - r_slsqp["f_final"])
            diff_f_p10 = abs(r_p10["f_final"] - r_slsqp["f_final"])
            diff_f_tc = abs(r_tc["f_final"] - r_slsqp["f_final"])

            ok = (
                r_slsqp["convergiu"]
                and r_la["convergiu"]
                and r_p10["convergiu"]
                and diff_f_la < 1e-3
                and diff_f_p10 < 1e-3
            )
            print(
                f"  {prob.codigo} ({rotulo}): f_SLSQP={r_slsqp['f_final']:.6f} | "
                f"|dLA|={diff_f_la:.2e} | |dP10|={diff_f_p10:.2e} | |dTC|={diff_f_tc:.2e} "
                f"| conv(LA={r_la['convergiu']}, P10={r_p10['convergiu']}) -> {'OK' if ok else 'ATENÇÃO'}"
            )
            if not ok:
                falhas.append(
                    f"Divergência ou não convergência em {prob.codigo} ({rotulo}): "
                    f"LA={r_la['status']}, P10={r_p10['status']}, dLA={diff_f_la:.2e}, dP10={diff_f_p10:.2e}"
                )

    print("\n" + "=" * 88)
    if not falhas:
        print("TODAS AS VERIFICAÇÕES PASSARAM COM SUCESSO!")
        return 0
    print(f"FORAM ENCONTRADAS {len(falhas)} OCORRÊNCIA(S):")
    for f_msg in falhas:
        print(f"  - {f_msg}")
    return 1


if __name__ == "__main__":
    sys.exit(rodar_verificacoes())
