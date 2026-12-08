"""
main.py
=======
Ponto de entrada principal do 3º Projeto Computacional de Programação Não-Linear (UFC)
— Métodos de Otimização Restrita.

Dupla (Graduação):
- Gabriel Loiola de Alencar Dantas
- Luiza Isabelle da Silva Nepomuceno
Matrículas: 564767 e 567128

Problemas sorteados (4 problemas -> 40 experimentos centrais):
- Grupo 1 (Igualdade):    TP_6
- Grupo 2 (Desigualdade): TP_9, TP_11
- Grupo 3 (Mistas):       TP_16

Exemplos de uso (Manual de Uso CLI):
    python main.py
    python main.py --problema TP_9 --ponto xA
    python main.py --problema TP_11 --x0 "0.5,0.5" --metodo penalidade --gamma 10
    python main.py --subsolver scipy_bfgs --sem-graficos
    python main.py --verificar-derivadas
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from graficos import gerar_todos_graficos_cenario
from metodos_restritos import (
    metodo_lagrangeano_aumentado,
    metodo_penalidade_exterior,
    metodo_solver_profissional,
)
from problemas_restritos import (
    MAPA_PROBLEMAS,
    SUITE_PROBLEMAS,
    ProblemaRestrito,
    verificar_derivadas_analiticas,
)


GAMMAS_PADRAO = [2.0, 10.0, 50.0]


def formatar_vetor(v: np.ndarray, casas: int = 6) -> str:
    return "[" + ", ".join(f"{float(val):.{casas}f}" for val in v) + "]"


def imprimir_trajetoria_externa(res: Dict[str, Any]) -> None:
    """Imprime a sequência de pontos gerada nos laços externos do método."""
    hist = res["historico"]
    print(f"   * {res['metodo']} — {res['status']} (tempo: {res['tempo_s']*1000:.2f} ms)")
    if res["tipo"] == "solver_profissional":
        print(
            f"     x* = {formatar_vetor(res['x_final'])} | f* = {res['f_final']:.8e} "
            f"| r(x*) = {res['r_final']:.3e} | ||grad_L|| = {res['norm_grad_L_final']:.3e}"
        )
        if len(res["lam_final"]) > 0:
            print(f"     lam* = {formatar_vetor(res['lam_final'], 5)}")
        if len(res["mu_mult_final"]) > 0:
            print(f"     mu*  = {formatar_vetor(res['mu_mult_final'], 5)}")
        return

    cab = f"     {'k':>2} | {'param':>9} | {'f(x_k)':>13} | {'r(x_k)':>10} | {'||grad_L||':>10} | {'kappa':>10} | {'it_in':>5} | x_k"
    print(cab)
    # Mostra até 8 primeiras e 4 últimas iterações se histórico for longo (para legibilidade)
    n_h = len(hist)
    if n_h <= 14:
        indices = list(range(n_h))
    else:
        indices = list(range(8)) + [-1] + list(range(n_h - 4, n_h))

    for idx in indices:
        if idx == -1:
            print("     ...")
            continue
        h = hist[idx]
        kp_str = f"{h['kappa']:10.2e}" if np.isfinite(h["kappa"]) else f"{'inf':>10}"
        print(
            f"     {h['k']:2d} | {h['param_pen']:9.2e} | {h['f']:13.6e} | "
            f"{h['r']:10.3e} | {h['norm_grad_L']:10.3e} | {kp_str} | {h['nit_int']:5d} | {formatar_vetor(h['x'], 5)}"
        )


def executar_cenario_completo(
    prob: ProblemaRestrito,
    x0: np.ndarray,
    subsolver: str = "bfgs_proprio",
    busca_linear: str = "interpolacao",
    incluir_trust_constr: bool = True,
) -> List[Dict[str, Any]]:
    """
    Executa os 5 experimentos obrigatórios por (problema, ponto inicial):
      1. Penalidade Exterior (gamma = 2)
      2. Penalidade Exterior (gamma = 10)
      3. Penalidade Exterior (gamma = 50)
      4. Lagrangeano Aumentado (Hestenes-Powell / Powell-Rockafellar)
      5. Solver Profissional (SciPy SLSQP)
    E, opcionalmente, validação cruzada com SciPy 'trust-constr'.
    """
    resultados: List[Dict[str, Any]] = []

    for gamma in GAMMAS_PADRAO:
        resultados.append(
            metodo_penalidade_exterior(
                prob,
                x0,
                gamma=gamma,
                mu0=1.0,
                subsolver=subsolver,
                busca_linear=busca_linear,
            )
        )

    resultados.append(
        metodo_lagrangeano_aumentado(
            prob,
            x0,
            rho0=1.0,
            subsolver=subsolver,
            busca_linear=busca_linear,
        )
    )

    resultados.append(metodo_solver_profissional(prob, x0, solver="SLSQP"))

    if incluir_trust_constr:
        resultados.append(metodo_solver_profissional(prob, x0, solver="trust-constr"))

    return resultados


def _serializar_para_json(obj: Any) -> Any:
    """Converte tipos NumPy e valores não-finitos para JSON válido."""
    if isinstance(obj, np.ndarray):
        return [_serializar_para_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        if np.isnan(obj):
            return None
        if np.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _serializar_para_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serializar_para_json(v) for v in obj]
    return obj


def exportar_csv(linhas: List[Dict[str, Any]], caminho_csv: Path) -> None:
    """Exporta lista de dicionários para arquivo CSV UTF-8."""
    if not linhas:
        return
    caminho_csv.parent.mkdir(parents=True, exist_ok=True)
    campos = list(linhas[0].keys())
    with caminho_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=campos)
        writer.writeheader()
        writer.writerows(linhas)


def exportar_tabelas_latex(linhas_principais: List[Dict[str, Any]], caminho_tex: Path) -> None:
    """
    Gera arquivo .tex com tabelas formatadas em booktabs (prontas para copiar
    ou importar via \\input no Overleaf).
    """
    caminho_tex.parent.mkdir(parents=True, exist_ok=True)
    blocos: List[str] = [
        "% Tabelas geradas automaticamente por main.py — 3º Projeto de PNL (UFC)",
        "% Requer no preâmbulo: \\usepackage{booktabs}",
        "",
    ]

    problemas_unicos = []
    for row in linhas_principais:
        if row["problema"] not in problemas_unicos:
            problemas_unicos.append(row["problema"])

    for cod in problemas_unicos:
        sub = [r for r in linhas_principais if r["problema"] == cod]
        cod_tex = cod.replace("_", r"\_")
        blocos.append(r"\begin{table}[htbp]")
        blocos.append(r"\centering")
        blocos.append(rf"\caption{{Resultados numéricos comparativos para o problema {cod_tex}.}}")
        blocos.append(rf"\label{{tab:{cod.lower()}}}")
        blocos.append(r"\resizebox{\textwidth}{!}{%")
        blocos.append(r"\begin{tabular}{llrrrrrrr}")
        blocos.append(r"\toprule")
        blocos.append(
            r"Ponto & Método & $k_{\mathrm{ext}}$ & $\mathrm{it}_{\mathrm{int}}$ & "
            r"$f(x^*)$ & $r(x^*)$ & $\|\nabla_x \mathcal{L}\|$ & $\kappa_{\mathrm{final}}$ & Conv. \\"
        )
        blocos.append(r"\midrule")

        for r in sub:
            ponto_tex = r["ponto"].replace("_", r"\_")
            met_tex = (
                r["metodo"]
                .replace("gamma=", r"$\gamma=$")
                .replace("_", r"\_")
            )
            kp = r["kappa_final"]
            kp_str = f"{kp:.2e}" if (kp is not None and np.isfinite(kp)) else "---"
            conv_str = "Sim" if r["convergiu"] else "Não"
            blocos.append(
                f"{ponto_tex} & {met_tex} & {r['iter_ext']} & {r['iter_int_total']} & "
                f"{r['f_final']:.6f} & {r['r_final']:.2e} & {r['norm_grad_L_final']:.2e} & "
                f"{kp_str} & {conv_str} \\\\"
            )

        blocos.append(r"\bottomrule")
        blocos.append(r"\end{tabular}%")
        blocos.append(r"}")
        blocos.append(r"\end{table}")
        blocos.append("")

    caminho_tex.write_text("\n".join(blocos), encoding="utf-8")


def _extrair_linha_resumo(prob: ProblemaRestrito, rotulo_ponto: str, res: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "problema": prob.codigo,
        "grupo": prob.grupo,
        "ponto": rotulo_ponto,
        "metodo": res["metodo"],
        "iter_ext": res["iter_ext"],
        "iter_int_total": res["iter_int_total"],
        "nfev_total": res["nfev_total"],
        "ngev_total": res["ngev_total"],
        "f_final": res["f_final"],
        "r_final": res["r_final"],
        "norm_grad_L_final": res["norm_grad_L_final"],
        "kappa_final": res["kappa_final"],
        "param_pen_final": res["param_pen_final"],
        "x_final": formatar_vetor(res["x_final"], 6),
        "tempo_ms": round(res["tempo_s"] * 1000.0, 3),
        "convergiu": res["convergiu"],
        "status": res["status"],
    }


def executar_suite_completa(
    problemas_alvo: List[ProblemaRestrito],
    pontos_filtro: Optional[List[str]] = None,
    subsolver: str = "bfgs_proprio",
    busca_linear: str = "interpolacao",
    gerar_graficos: bool = True,
    executar_robustez: bool = True,
    pasta_saida: Path = Path("resultados"),
) -> None:
    """Executa todos os 40 experimentos centrais, testes de robustez e exportações."""
    pasta_figuras = pasta_saida / "figuras"
    pasta_saida.mkdir(parents=True, exist_ok=True)

    print("=" * 108)
    print("3º PROJETO COMPUTACIONAL DE PNL (UFC) — MÉTODOS DE OTIMIZAÇÃO RESTRITA")
    print("Dupla: Gabriel Loiola de Alencar Dantas & Luiza Isabelle da Silva Nepomuceno (564767 / 567128)")
    print(f"Subsolver interno: {subsolver} | Busca linear 1D: {busca_linear}")
    print("=" * 108)

    linhas_principais: List[Dict[str, Any]] = []
    linhas_robustez: List[Dict[str, Any]] = []
    dados_json: Dict[str, Any] = {
        "configuracao": {
            "subsolver": subsolver,
            "busca_linear": busca_linear,
            "gammas": GAMMAS_PADRAO,
            "mu0": 1.0,
            "rho0": 1.0,
            "tol_viol": 1e-5,
            "tol_grad": 1e-4,
            "max_iter_ext": 35,
        },
        "experimentos_principais": {},
        "testes_robustez": {},
    }

    total_experimentos_obrigatorios = 0

    for prob in problemas_alvo:
        print(f"\n{'#' * 108}")
        print(f"PROBLEMA {prob.codigo} ({prob.grupo}, n={prob.dimensao}): {prob.nome}")
        print(f"Restrições: {' | '.join(prob.descricao_restricoes)}")
        print(f"x0_A = {formatar_vetor(prob.x0_A, 3)} | x0_B = {formatar_vetor(prob.x0_B, 3)}")
        print(f"{'#' * 108}")

        dados_json["experimentos_principais"][prob.codigo] = {}
        cenarios = [("xA", prob.x0_A), ("xB", prob.x0_B)]
        if pontos_filtro:
            cenarios = [c for c in cenarios if c[0] in pontos_filtro]

        for rotulo_ponto, x0 in cenarios:
            print(f"\n>>> Cenário {prob.codigo} — Ponto {rotulo_ponto} = {formatar_vetor(x0, 4)}")
            print("-" * 108)
            print(
                f"{'Método':<24} | {'k_ext':>5} | {'it_in':>5} | {'f(x*)':>13} | "
                f"{'r(x*)':>10} | {'||grad_L||':>10} | {'kappa':>10} | {'Conv'}"
            )
            print("-" * 108)

            resultados = executar_cenario_completo(
                prob, x0, subsolver=subsolver, busca_linear=busca_linear, incluir_trust_constr=True
            )
            # Os 5 primeiros correspondem à matriz oficial de 40 experimentos
            total_experimentos_obrigatorios += 5

            x_ref_slsqp = next(
                (r["x_final"] for r in resultados if r.get("solver") == "SLSQP"), None
            )

            for res in resultados:
                kp = res["kappa_final"]
                kp_str = f"{kp:10.2e}" if (kp is not None and np.isfinite(kp)) else f"{'---':>10}"
                conv_str = "SIM" if res["convergiu"] else "NÃO"
                print(
                    f"{res['metodo']:<24} | {res['iter_ext']:5d} | {res['iter_int_total']:5d} | "
                    f"{res['f_final']:13.6e} | {res['r_final']:10.3e} | "
                    f"{res['norm_grad_L_final']:10.3e} | {kp_str} | {conv_str}"
                )
                linhas_principais.append(_extrair_linha_resumo(prob, rotulo_ponto, res))

            print("-" * 108)
            for res in resultados:
                if res.get("solver") == "trust-constr":
                    continue
                imprimir_trajetoria_externa(res)

            dados_json["experimentos_principais"][prob.codigo][rotulo_ponto] = {
                "x0": x0,
                "resultados": resultados,
            }

            if gerar_graficos:
                # Gera G.1, G.2 e G.3 (excluindo trust-constr da legenda para não poluir)
                res_plot = [r for r in resultados if r.get("solver") != "trust-constr"]
                gerar_todos_graficos_cenario(
                    prob, res_plot, x0, rotulo_ponto, pasta_figuras, x_ref=x_ref_slsqp
                )

        # Testes extras de robustez (Observação Adicional sobre Robustez - pág. 8 do PDF)
        if executar_robustez:
            print(f"\n--- Testes Extras de Robustez ({prob.codigo}) ---")
            dados_json["testes_robustez"][prob.codigo] = {}
            for rotulo_extra, x0_extra in prob.pontos_extras.items():
                res_pen10 = metodo_penalidade_exterior(
                    prob, x0_extra, gamma=10.0, subsolver=subsolver, busca_linear=busca_linear
                )
                res_la = metodo_lagrangeano_aumentado(
                    prob, x0_extra, subsolver=subsolver, busca_linear=busca_linear
                )
                res_slsqp = metodo_solver_profissional(prob, x0_extra, solver="SLSQP")
                lista_extra = [res_pen10, res_la, res_slsqp]
                dados_json["testes_robustez"][prob.codigo][rotulo_extra] = {
                    "x0": x0_extra,
                    "resultados": lista_extra,
                }
                for r in lista_extra:
                    linhas_robustez.append(_extrair_linha_resumo(prob, rotulo_extra, r))
                    print(
                        f"  {rotulo_extra:<26} | {r['metodo']:<22} | f={r['f_final']:12.6e} "
                        f"| r={r['r_final']:9.2e} | x*={formatar_vetor(r['x_final'], 4)} | conv={r['convergiu']}"
                    )

    # Exportação de resultados estruturados
    exportar_csv(linhas_principais, pasta_saida / "resumo_experimentos.csv")
    if linhas_robustez:
        exportar_csv(linhas_robustez, pasta_saida / "robustez_pontos_extras.csv")
    exportar_tabelas_latex(linhas_principais, pasta_saida / "tabelas_latex.tex")

    with (pasta_saida / "resultados_completos.json").open("w", encoding="utf-8") as fp:
        json.dump(_serializar_para_json(dados_json), fp, indent=2, ensure_ascii=False)

    print("\n" + "=" * 108)
    print(f"EXECUÇÃO CONCLUÍDA! Experimentos centrais executados: {total_experimentos_obrigatorios}")
    print(f"Arquivos gerados em: {pasta_saida.resolve()}")
    print("  - resumo_experimentos.csv")
    if linhas_robustez:
        print("  - robustez_pontos_extras.csv")
    print("  - tabelas_latex.tex")
    print("  - resultados_completos.json")
    if gerar_graficos:
        print(f"  - figuras/ (G.1, G.2 e G.3 em PNG 300 dpi e PDF vetorial)")
    print("=" * 108)


def executar_unico(
    prob: ProblemaRestrito,
    x0: np.ndarray,
    metodo: str,
    gamma: float,
    subsolver: str,
    busca_linear: str,
) -> None:
    """Executa uma única configuração personalizada (útil para o Manual de Uso)."""
    print(f"Executando {prob.codigo} a partir de x0 = {formatar_vetor(x0, 4)} | método = {metodo}")
    if metodo == "penalidade":
        res = metodo_penalidade_exterior(
            prob, x0, gamma=gamma, subsolver=subsolver, busca_linear=busca_linear
        )
    elif metodo == "lagrangeano":
        res = metodo_lagrangeano_aumentado(
            prob, x0, subsolver=subsolver, busca_linear=busca_linear
        )
    elif metodo == "slsqp":
        res = metodo_solver_profissional(prob, x0, solver="SLSQP")
    elif metodo == "trust-constr":
        res = metodo_solver_profissional(prob, x0, solver="trust-constr")
    else:
        raise ValueError(f"Método inválido: {metodo}")
    imprimir_trajetoria_externa(res)


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="3º Projeto Computacional de PNL (UFC) — Otimização Não-Linear Restrita"
    )
    parser.add_argument(
        "--problema",
        choices=list(MAPA_PROBLEMAS.keys()),
        help="Executa apenas um problema específico (ex.: TP_6, TP_9, TP_11, TP_16).",
    )
    parser.add_argument(
        "--ponto",
        choices=["xA", "xB"],
        help="Seleciona apenas o ponto inicial padrão (xA) ou refletido (xB).",
    )
    parser.add_argument(
        "--x0",
        type=str,
        help="Ponto inicial personalizado separado por vírgulas (ex.: '0.5,0.5'). Requer --problema.",
    )
    parser.add_argument(
        "--metodo",
        choices=["penalidade", "lagrangeano", "slsqp", "trust-constr"],
        help="Executa apenas um método específico (em conjunto com --problema).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=10.0,
        help="Fator de crescimento da penalidade quando --metodo penalidade (padrão: 10.0).",
    )
    parser.add_argument(
        "--subsolver",
        choices=["bfgs_proprio", "scipy_bfgs", "sr1"],
        default="bfgs_proprio",
        help="Resolvedor irrestrito interno (padrão: bfgs_proprio).",
    )
    parser.add_argument(
        "--busca-linear",
        choices=["interpolacao", "bissecao", "armijo"],
        default="interpolacao",
        help="Busca linear 1D usada no BFGS próprio (padrão: interpolacao).",
    )
    parser.add_argument(
        "--sem-graficos",
        action="store_true",
        help="Desativa a geração de gráficos PNG/PDF.",
    )
    parser.add_argument(
        "--sem-robustez",
        action="store_true",
        help="Desativa os testes com pontos iniciais extras de robustez.",
    )
    parser.add_argument(
        "--verificar-derivadas",
        action="store_true",
        help="Valida todas as derivadas analíticas contra diferenças finitas centrais e encerra.",
    )
    parser.add_argument(
        "--saida",
        type=str,
        default="resultados",
        help="Diretório de saída para CSV, JSON, tabelas LaTeX e figuras (padrão: resultados).",
    )
    return parser


def main() -> None:
    parser = criar_parser()
    args = parser.parse_args()

    if args.verificar_derivadas:
        print("Verificação de derivadas analíticas vs. diferenças finitas centrais (eps = 1e-6):")
        for prob in SUITE_PROBLEMAS:
            erros = verificar_derivadas_analiticas(prob)
            resumo = ", ".join(f"{k}={v:.2e}" for k, v in erros.items())
            print(f"  {prob.codigo}: {resumo}")
        return

    if args.x0 is not None:
        if not args.problema:
            parser.error("--x0 exige a especificação de --problema.")
        prob = MAPA_PROBLEMAS[args.problema]
        x0_custom = np.array([float(v.strip()) for v in args.x0.split(",")], dtype=float)
        if len(x0_custom) != prob.dimensao:
            parser.error(f"{prob.codigo} tem dimensão {prob.dimensao}, mas --x0 forneceu {len(x0_custom)} valores.")
        if args.metodo:
            executar_unico(prob, x0_custom, args.metodo, args.gamma, args.subsolver, args.busca_linear)
        else:
            resultados = executar_cenario_completo(
                prob, x0_custom, subsolver=args.subsolver, busca_linear=args.busca_linear
            )
            for res in resultados:
                imprimir_trajetoria_externa(res)
        return

    if args.metodo is not None:
        if not args.problema:
            parser.error("--metodo exige a especificação de --problema.")
        prob = MAPA_PROBLEMAS[args.problema]
        x0 = prob.x0_B if args.ponto == "xB" else prob.x0_A
        executar_unico(prob, x0, args.metodo, args.gamma, args.subsolver, args.busca_linear)
        return

    problemas = [MAPA_PROBLEMAS[args.problema]] if args.problema else SUITE_PROBLEMAS
    pontos_filtro = [args.ponto] if args.ponto else None

    executar_suite_completa(
        problemas_alvo=problemas,
        pontos_filtro=pontos_filtro,
        subsolver=args.subsolver,
        busca_linear=args.busca_linear,
        gerar_graficos=not args.sem_graficos,
        executar_robustez=not args.sem_robustez,
        pasta_saida=Path(args.saida),
    )


if __name__ == "__main__":
    main()
