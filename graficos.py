"""
graficos.py
===========
Geração dos gráficos obrigatórios (Seção 5.3 do enunciado) em alta resolução
(PNG 300 dpi + PDF vetorial para inclusão direta no Overleaf/LaTeX):

- G.1: Trajetória da sequência {x_k} no plano de variáveis 2D (ou projeções
       (x1, x2) e (x3, x4) para o problema 4D TP_16), com curvas de nível de f(x),
       fronteiras das restrições e sobreposição dos regimes gamma = 2, 10, 50
       + Lagrangeano Aumentado.
- G.2: Gráfico semilogarítmico de decaimento da violação de viabilidade
       log10 r(x_k) vs. laço externo k.
- G.3: Gráfico da evolução do condicionamento espectral kappa(nabla^2 P)
       (e kappa(nabla^2 L_A)) em escala logarítmica vs. k.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Backend não-interativo para geração limpa em lote
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from problemas_restritos import ProblemaRestrito


# Estilo visual consistente e acadêmico (pronto para LaTeX/Overleaf)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

ESTILOS_METODOS = {
    "Penalidade (gamma=2)": {
        "color": "#1f77b4",
        "marker": "o",
        "linestyle": "-",
        "linewidth": 1.8,
        "markersize": 4.2,
        "label": r"Penalidade ($\gamma = 2$, Lento)",
    },
    "Penalidade (gamma=10)": {
        "color": "#ff7f0e",
        "marker": "s",
        "linestyle": "--",
        "linewidth": 1.8,
        "markersize": 4.5,
        "label": r"Penalidade ($\gamma = 10$, Médio)",
    },
    "Penalidade (gamma=50)": {
        "color": "#d62728",
        "marker": "^",
        "linestyle": "-.",
        "linewidth": 1.9,
        "markersize": 5.2,
        "label": r"Penalidade ($\gamma = 50$, Rápido)",
    },
    "Lagrangeano Aumentado": {
        "color": "#2ca02c",
        "marker": "D",
        "linestyle": ":",
        "linewidth": 2.0,
        "markersize": 4.5,
        "label": "Lagrangeano Aumentado",
    },
}


def _salvar_figura(fig: plt.Figure, caminho_base: Path) -> List[Path]:
    """Salva a figura em PNG (300 dpi) e PDF (vetorial para Overleaf)."""
    caminho_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = caminho_base.with_suffix(".png")
    pdf_path = caminho_base.with_suffix(".pdf")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def _extrair_estilo(nome_metodo: str) -> Dict[str, Any]:
    return ESTILOS_METODOS.get(
        nome_metodo,
        {
            "color": "#6a3d9a",
            "marker": "x",
            "linestyle": "-",
            "linewidth": 1.5,
            "markersize": 4.0,
            "label": nome_metodo,
        },
    )


def _desenhar_trajetoria_2d(
    ax: plt.Axes,
    prob: ProblemaRestrito,
    resultados: List[Dict[str, Any]],
    x0: np.ndarray,
    x_ref: Optional[np.ndarray] = None,
    titulo: str = "",
) -> None:
    """Desenha curvas de nível, restrições e trajetórias {x_k} para problemas 2D."""
    # Determina limites cobrindo apenas as trajetórias iterativas plotadas (Penalidade e LA)
    pts = [x0, prob.x_otimo_irrestrito]
    if x_ref is not None:
        pts.append(x_ref)
    for res in resultados:
        if res["tipo"] == "solver_profissional":
            continue
        for h in res["historico"]:
            pts.append(h["x"])
    pts_arr = np.array(pts, dtype=float)

    if prob.limites_plot is not None:
        xmin, xmax, ymin, ymax = prob.limites_plot
        xmin = min(xmin, float(np.min(pts_arr[:, 0])) - 0.35)
        xmax = max(xmax, float(np.max(pts_arr[:, 0])) + 0.35)
        ymin = min(ymin, float(np.min(pts_arr[:, 1])) - 0.35)
        ymax = max(ymax, float(np.max(pts_arr[:, 1])) + 0.35)
    else:
        xmin, xmax = float(np.min(pts_arr[:, 0])) - 0.8, float(np.max(pts_arr[:, 0])) + 0.8
        ymin, ymax = float(np.min(pts_arr[:, 1])) - 0.8, float(np.max(pts_arr[:, 1])) + 0.8

    xg = np.linspace(xmin, xmax, 260)
    yg = np.linspace(ymin, ymax, 260)
    X, Y = np.meshgrid(xg, yg)

    # Avaliação vetorizada de f(x) sobre a grade
    Z = np.empty_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = prob.f(np.array([X[i, j], Y[i, j]]))

    # Níveis log-espaçados (captura tanto vales estreitos tipo Rosenbrock quanto quadráticas)
    z_min = float(np.nanmin(Z))
    z_shift = Z - z_min + 1e-3
    niveis_log = np.geomspace(
        max(1e-2, float(np.percentile(z_shift, 2))),
        float(np.percentile(z_shift, 96)),
        18,
    )
    niveis = niveis_log + z_min - 1e-3

    ax.contourf(X, Y, Z, levels=niveis, cmap="viridis", alpha=0.18)
    ax.contour(X, Y, Z, levels=niveis, colors="#444444", linewidths=0.55, alpha=0.45)

    # Restrições de igualdade h_j(x) = 0
    if prob.n_igualdades > 0:
        cores_h = ["#000000", "#4b0082"]
        for idx_h in range(prob.n_igualdades):
            Zh = np.empty_like(X)
            for i in range(X.shape[0]):
                for j in range(X.shape[1]):
                    Zh[i, j] = prob.h(np.array([X[i, j], Y[i, j]]))[idx_h]
            cs = ax.contour(
                X,
                Y,
                Zh,
                levels=[0.0],
                colors=[cores_h[idx_h % len(cores_h)]],
                linewidths=1.8,
                linestyles="-",
            )
            ax.clabel(cs, fmt={0.0: f"$h_{idx_h + 1}=0$"}, fontsize=8, inline=True)

    # Restrições de desigualdade g_i(x) <= 0 e região viável sombreada
    extra_handles = []
    if prob.n_desigualdades > 0:
        viavel = np.ones_like(X, dtype=bool)
        cores_g = ["#1b4f72", "#78281f"]
        for idx_g in range(prob.n_desigualdades):
            Zg = np.empty_like(X)
            for i in range(X.shape[0]):
                for j in range(X.shape[1]):
                    Zg[i, j] = prob.g(np.array([X[i, j], Y[i, j]]))[idx_g]
            viavel &= Zg <= 0.0
            cs = ax.contour(
                X,
                Y,
                Zg,
                levels=[0.0],
                colors=[cores_g[idx_g % len(cores_g)]],
                linewidths=1.8,
                linestyles="-",
            )
            ax.clabel(cs, fmt={0.0: f"$g_{idx_g + 1}=0$"}, fontsize=8, inline=True)

        ax.contourf(
            X,
            Y,
            viavel.astype(float),
            levels=[0.5, 1.5],
            colors=["#2ecc71"],
            alpha=0.22,
        )
        extra_handles.append(
            Patch(facecolor="#2ecc71", alpha=0.35, edgecolor="#1b4f72", label="Região Viável")
        )

    # Trajetórias dos métodos iterativos
    for res in resultados:
        if res["tipo"] == "solver_profissional":
            continue
        est = _extrair_estilo(res["metodo"])
        xs = np.array([h["x"] for h in res["historico"]], dtype=float)
        ax.plot(
            xs[:, 0],
            xs[:, 1],
            color=est["color"],
            marker=est["marker"],
            linestyle=est["linestyle"],
            linewidth=est["linewidth"],
            markersize=est["markersize"],
            label=est["label"],
            zorder=4,
        )

    # Pontos especiais
    ax.scatter(
        x0[0], x0[1], c="black", marker="P", s=95, zorder=6, label=r"Ponto inicial $x^0$"
    )
    ax.scatter(
        prob.x_otimo_irrestrito[0],
        prob.x_otimo_irrestrito[1],
        c="#8e44ad",
        marker="X",
        s=95,
        zorder=6,
        label=r"Ótimo irrestrito $x^*_{\mathrm{irr}}$",
    )
    if x_ref is not None:
        ax.scatter(
            x_ref[0],
            x_ref[1],
            c="#f1c40f",
            edgecolors="black",
            linewidths=0.9,
            marker="*",
            s=170,
            zorder=7,
            label=r"Ótimo restrito $x^*$",
        )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(titulo or f"G.1 — Trajetória em 2D ({prob.codigo})")

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + extra_handles, labels + [h.get_label() for h in extra_handles], loc="best", framealpha=0.88)


def gerar_grafico_g1(
    prob: ProblemaRestrito,
    resultados: List[Dict[str, Any]],
    x0: np.ndarray,
    rotulo_ponto: str,
    pasta_figuras: Path,
    x_ref: Optional[np.ndarray] = None,
) -> List[Path]:
    """
    Gera o gráfico G.1 (Trajetória da Sequência {x_k} no Plano de Variáveis 2D).
    Para TP_16 (n=4), gera projeções em (x1, x2) e (x3, x4) com fatia no ótimo.
    """
    if prob.dimensao == 2:
        fig, ax = plt.subplots(figsize=(7.6, 5.8))
        _desenhar_trajetoria_2d(
            ax,
            prob,
            resultados,
            x0,
            x_ref=x_ref,
            titulo=f"G.1 — Trajetória no Plano $(x_1, x_2)$: {prob.codigo} ({rotulo_ponto})",
        )
        return _salvar_figura(fig, pasta_figuras / f"g1_trajetoria_{prob.codigo}_{rotulo_ponto}")

    # Caso 4D (TP_16): projeções nos planos (x1, x2) e (x3, x4)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4))
    ref = x_ref if x_ref is not None else np.zeros(prob.dimensao)

    # --- Painel esquerdo: projeção (x1, x2) com restrição circular g1(x) <= 0 ---
    ax1 = axes[0]
    pts_12 = [x0[:2], prob.x_otimo_irrestrito[:2], ref[:2]]
    for res in resultados:
        if res["tipo"] != "solver_profissional":
            for h in res["historico"]:
                pts_12.append(h["x"][:2])
    pts_12_arr = np.array(pts_12)
    x1min, x1max = min(-1.4, float(pts_12_arr[:, 0].min()) - 0.35), max(1.4, float(pts_12_arr[:, 0].max()) + 0.35)
    x2min, x2max = min(-1.4, float(pts_12_arr[:, 1].min()) - 0.35), max(1.4, float(pts_12_arr[:, 1].max()) + 0.35)

    xg1 = np.linspace(x1min, x1max, 200)
    yg1 = np.linspace(x2min, x2max, 200)
    X1, X2 = np.meshgrid(xg1, yg1)
    Z12 = np.empty_like(X1)
    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            Z12[i, j] = prob.f(np.array([X1[i, j], X2[i, j], ref[2], ref[3]]))

    z12_min = float(np.nanmin(Z12))
    niveis12 = np.geomspace(1e-2, float(np.percentile(Z12 - z12_min + 1e-3, 95)), 16) + z12_min - 1e-3
    ax1.contourf(X1, X2, Z12, levels=niveis12, cmap="viridis", alpha=0.16)
    ax1.contour(X1, X2, Z12, levels=niveis12, colors="#555555", linewidths=0.5, alpha=0.45)

    # Disco viável g1(x) = x1^2 + x2^2 - 1 <= 0
    theta = np.linspace(0.0, 2.0 * np.pi, 300)
    ax1.fill(np.cos(theta), np.sin(theta), color="#2ecc71", alpha=0.20, label=r"Viável $g_1(x)\leq 0$")
    ax1.plot(np.cos(theta), np.sin(theta), color="#1b4f72", linewidth=1.8, label=r"$g_1(x)=x_1^2+x_2^2-1=0$")

    for res in resultados:
        if res["tipo"] == "solver_profissional":
            continue
        est = _extrair_estilo(res["metodo"])
        xs = np.array([h["x"] for h in res["historico"]], dtype=float)
        ax1.plot(
            xs[:, 0], xs[:, 1],
            color=est["color"], marker=est["marker"], linestyle=est["linestyle"],
            linewidth=est["linewidth"], markersize=est["markersize"], label=est["label"], zorder=4,
        )

    ax1.scatter(x0[0], x0[1], c="black", marker="P", s=90, zorder=6, label=r"$x^0$")
    ax1.scatter(ref[0], ref[1], c="#f1c40f", edgecolors="black", marker="*", s=160, zorder=7, label=r"$x^*$")
    ax1.set_xlim(x1min, x1max)
    ax1.set_ylim(x2min, x2max)
    ax1.set_xlabel("$x_1$")
    ax1.set_ylabel("$x_2$")
    ax1.set_title(f"Projeção $(x_1, x_2)$ — Fronteira $g_1(x)\\leq 0$")
    ax1.legend(loc="best", fontsize=7.8, framealpha=0.88)

    # --- Painel direito: projeção (x3, x4) com fatia de h1(x)=0 em (x1*, x2*) ---
    ax2 = axes[1]
    pts_34 = [x0[2:], prob.x_otimo_irrestrito[2:], ref[2:]]
    for res in resultados:
        if res["tipo"] != "solver_profissional":
            for h in res["historico"]:
                pts_34.append(h["x"][2:])
    pts_34_arr = np.array(pts_34)
    x3min, x3max = float(pts_34_arr[:, 0].min()) - 0.45, float(pts_34_arr[:, 0].max()) + 0.45
    x4min, x4max = float(pts_34_arr[:, 1].min()) - 0.45, float(pts_34_arr[:, 1].max()) + 0.45

    xg3 = np.linspace(x3min, x3max, 200)
    yg4 = np.linspace(x4min, x4max, 200)
    X3, X4 = np.meshgrid(xg3, yg4)
    Z34 = np.empty_like(X3)
    for i in range(X3.shape[0]):
        for j in range(X3.shape[1]):
            Z34[i, j] = prob.f(np.array([ref[0], ref[1], X3[i, j], X4[i, j]]))

    z34_min = float(np.nanmin(Z34))
    niveis34 = np.geomspace(1e-2, float(np.percentile(Z34 - z34_min + 1e-3, 95)), 16) + z34_min - 1e-3
    ax2.contourf(X3, X4, Z34, levels=niveis34, cmap="viridis", alpha=0.16)
    ax2.contour(X3, X4, Z34, levels=niveis34, colors="#555555", linewidths=0.5, alpha=0.45)

    # Fatia da restrição linear h1(x1*, x2*, x3, x4) = 0 => x4 = (2 - x1* - 2*x2* - 3*x3) / 4
    x4_line = (2.0 - ref[0] - 2.0 * ref[1] - 3.0 * xg3) / 4.0
    ax2.plot(xg3, x4_line, color="black", linewidth=1.8, label=r"Fatia $h_1(x_1^*,x_2^*,x_3,x_4)=0$")

    for res in resultados:
        if res["tipo"] == "solver_profissional":
            continue
        est = _extrair_estilo(res["metodo"])
        xs = np.array([h["x"] for h in res["historico"]], dtype=float)
        ax2.plot(
            xs[:, 2], xs[:, 3],
            color=est["color"], marker=est["marker"], linestyle=est["linestyle"],
            linewidth=est["linewidth"], markersize=est["markersize"], label=est["label"], zorder=4,
        )

    ax2.scatter(x0[2], x0[3], c="black", marker="P", s=90, zorder=6, label=r"$x^0$")
    ax2.scatter(ref[2], ref[3], c="#f1c40f", edgecolors="black", marker="*", s=160, zorder=7, label=r"$x^*$")
    ax2.set_xlim(x3min, x3max)
    ax2.set_ylim(x4min, x4max)
    ax2.set_xlabel("$x_3$")
    ax2.set_ylabel("$x_4$")
    ax2.set_title(f"Projeção $(x_3, x_4)$ — Fatia de $h_1(x)=0$")
    ax2.legend(loc="best", fontsize=7.8, framealpha=0.88)

    fig.suptitle(f"G.1 — Projeções 2D das Trajetórias: {prob.codigo} ({rotulo_ponto})", fontsize=12)
    fig.tight_layout()
    return _salvar_figura(fig, pasta_figuras / f"g1_trajetoria_{prob.codigo}_{rotulo_ponto}")


def gerar_grafico_g2(
    prob: ProblemaRestrito,
    resultados: List[Dict[str, Any]],
    rotulo_ponto: str,
    pasta_figuras: Path,
) -> List[Path]:
    """
    G.2: Gráfico Semilogarítmico de Decaimento da Violação de Viabilidade:
         log10 r(x_k) em função do número de laços externos k.
    """
    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    for res in resultados:
        if res["tipo"] == "solver_profissional":
            continue
        est = _extrair_estilo(res["metodo"])
        ks = [h["k"] for h in res["historico"]]
        rs = [max(float(h["r"]), 1e-16) for h in res["historico"]]
        log_rs = np.log10(rs)
        ax.plot(
            ks,
            log_rs,
            color=est["color"],
            marker=est["marker"],
            linestyle=est["linestyle"],
            linewidth=est["linewidth"],
            markersize=est["markersize"],
            label=est["label"],
        )

    ax.axhline(
        np.log10(1e-5),
        color="#555555",
        linestyle="--",
        linewidth=1.3,
        label=r"Tolerância $r(x_k) = 10^{-5}$",
    )
    ax.set_xlabel("Laço externo $k$")
    ax.set_ylabel(r"$\log_{10}\, r(x_k)$")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(f"G.2 — Decaimento da Violação de Viabilidade: {prob.codigo} ({rotulo_ponto})")
    ax.legend(loc="best", framealpha=0.9)
    fig.tight_layout()
    return _salvar_figura(fig, pasta_figuras / f"g2_violacao_{prob.codigo}_{rotulo_ponto}")


def gerar_grafico_g3(
    prob: ProblemaRestrito,
    resultados: List[Dict[str, Any]],
    rotulo_ponto: str,
    pasta_figuras: Path,
) -> List[Path]:
    """
    G.3: Gráfico de Evolução do Condicionamento Espectral:
         kappa(nabla^2 P(x_k; mu_k)) = lambda_max / lambda_min em escala logarítmica vs. k,
         incluindo kappa(nabla^2 L_A) do Lagrangeano Aumentado para contraste.
    """
    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    max_kappa_finito = 1.0
    for res in resultados:
        if res["tipo"] == "solver_profissional":
            continue
        est = _extrair_estilo(res["metodo"])
        ks = []
        kappas = []
        for h in res["historico"]:
            kp = float(h["kappa"])
            if np.isfinite(kp) and kp > 0.0:
                ks.append(h["k"])
                kappas.append(kp)
                max_kappa_finito = max(max_kappa_finito, kp)
        if ks:
            ax.semilogy(
                ks,
                kappas,
                color=est["color"],
                marker=est["marker"],
                linestyle=est["linestyle"],
                linewidth=est["linewidth"],
                markersize=est["markersize"],
                label=est["label"],
            )

    if max_kappa_finito >= 1e4:
        ax.axhline(
            1e8,
            color="#8b0000",
            linestyle="--",
            linewidth=1.3,
            label=r"Limiar crítico $\kappa = 10^8$",
        )

    ax.set_xlabel("Laço externo $k$")
    ax.set_ylabel(r"Condicionamento espectral $\kappa(\nabla^2 P)$ / $\kappa(\nabla^2 \mathcal{L}_A)$")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(f"G.3 — Evolução do Condicionamento Espectral: {prob.codigo} ({rotulo_ponto})")
    ax.legend(loc="best", framealpha=0.9)
    fig.tight_layout()
    return _salvar_figura(fig, pasta_figuras / f"g3_condicionamento_{prob.codigo}_{rotulo_ponto}")


def gerar_todos_graficos_cenario(
    prob: ProblemaRestrito,
    resultados: List[Dict[str, Any]],
    x0: np.ndarray,
    rotulo_ponto: str,
    pasta_figuras: Path,
    x_ref: Optional[np.ndarray] = None,
) -> List[Path]:
    """Gera G.1, G.2 e G.3 para um par (problema, ponto inicial)."""
    arquivos: List[Path] = []
    arquivos.extend(gerar_grafico_g1(prob, resultados, x0, rotulo_ponto, pasta_figuras, x_ref=x_ref))
    arquivos.extend(gerar_grafico_g2(prob, resultados, rotulo_ponto, pasta_figuras))
    arquivos.extend(gerar_grafico_g3(prob, resultados, rotulo_ponto, pasta_figuras))
    return arquivos
