"""
problemas_restritos.py
======================
Definição dos 4 problemas de otimização não-linear restrita sorteados para a dupla
(Matrículas 564767 e 567128 - Graduação Dupla - 3º Projeto Computacional de PNL / UFC):

- Grupo 1 (Restrições de Igualdade):     TP_6  (n = 2)
- Grupo 2 (Restrições de Desigualdade):  TP_9  (n = 2)
- Grupo 2 (Restrições de Desigualdade):  TP_11 (n = 2)
- Grupo 3 (Restrições Mistas):           TP_16 (n = 4)

Cada problema fornece, de forma estritamente analítica:
- f(x), grad_f(x), hess_f(x)
- h(x), jac_h(x), hess_h(x)  [restrições de igualdade h_j(x) = 0]
- g(x), jac_g(x), hess_g(x)  [restrições de desigualdade g_i(x) <= 0]
- Pontos iniciais padrão (x0_A), refletido (x0_B = -x0_A) e pontos extras de robustez.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class ProblemaRestrito:
    """Representação completa de um problema de otimização restrita."""

    codigo: str
    nome: str
    grupo: str
    dimensao: int
    f: Callable[[np.ndarray], float]
    grad_f: Callable[[np.ndarray], np.ndarray]
    hess_f: Callable[[np.ndarray], np.ndarray]
    h: Callable[[np.ndarray], np.ndarray]
    jac_h: Callable[[np.ndarray], np.ndarray]
    hess_h: Callable[[np.ndarray], List[np.ndarray]]
    g: Callable[[np.ndarray], np.ndarray]
    jac_g: Callable[[np.ndarray], np.ndarray]
    hess_g: Callable[[np.ndarray], List[np.ndarray]]
    x0_A: np.ndarray
    x0_B: np.ndarray
    pontos_extras: Dict[str, np.ndarray]
    x_otimo_irrestrito: np.ndarray
    f_otimo_irrestrito: float
    x_otimo_restrito_ref: Optional[np.ndarray] = None
    f_otimo_restrito_ref: Optional[float] = None
    limites_plot: Optional[Tuple[float, float, float, float]] = None
    descricao_restricoes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.x0_A = np.asarray(self.x0_A, dtype=float)
        self.x0_B = np.asarray(self.x0_B, dtype=float)
        self.x_otimo_irrestrito = np.asarray(self.x_otimo_irrestrito, dtype=float)
        if self.x_otimo_restrito_ref is not None:
            self.x_otimo_restrito_ref = np.asarray(self.x_otimo_restrito_ref, dtype=float)
        self.pontos_extras = {
            k: np.asarray(v, dtype=float) for k, v in self.pontos_extras.items()
        }

    @property
    def n_igualdades(self) -> int:
        return int(len(self.h(self.x0_A)))

    @property
    def n_desigualdades(self) -> int:
        return int(len(self.g(self.x0_A)))

    def violacao(self, x: np.ndarray) -> float:
        """
        Resíduo máximo de viabilidade conforme Equação (6) do enunciado:
            r(x) = max( max_j |h_j(x)|, max_i max(0, g_i(x)) )
        """
        x = np.asarray(x, dtype=float)
        hv = self.h(x)
        gv = self.g(x)
        max_h = float(np.max(np.abs(hv))) if hv.size > 0 else 0.0
        max_g = float(np.max(np.maximum(0.0, gv))) if gv.size > 0 else 0.0
        return max(max_h, max_g)

    def grad_lagrangeano(
        self,
        x: np.ndarray,
        lam: Optional[np.ndarray] = None,
        mu: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Gradiente do Lagrangeano clássico em relação a x:
            grad_x L(x, lam, mu) = grad f(x) + J_h(x)^T lam + J_g(x)^T mu
        """
        x = np.asarray(x, dtype=float)
        grad = self.grad_f(x).copy()
        if lam is not None and len(lam) > 0:
            grad = grad + self.jac_h(x).T @ np.asarray(lam, dtype=float)
        if mu is not None and len(mu) > 0:
            grad = grad + self.jac_g(x).T @ np.asarray(mu, dtype=float)
        return grad


# ==============================================================================
# Funções auxiliares para restrições vazias
# ==============================================================================

def _sem_restricoes_val(x: np.ndarray) -> np.ndarray:
    return np.empty(0, dtype=float)


def _sem_restricoes_jac(x: np.ndarray) -> np.ndarray:
    return np.empty((0, len(x)), dtype=float)


def _sem_restricoes_hess(x: np.ndarray) -> List[np.ndarray]:
    return []


# ==============================================================================
# TP_6 (Grupo 1 - Restrições de Igualdade, n = 2)
# f6(x) = 0.5*x1^2 + x2^2 - x1
# h1(x) = x1 + x2 - 3 = 0
# h2(x) = x1 - x2 - 1 = 0
# Pontos iniciais: x0_A = (-4.0, -2.0), x0_B = (4.0, 2.0)
# ==============================================================================

def f_tp6(x: np.ndarray) -> float:
    return float(0.5 * x[0] ** 2 + x[1] ** 2 - x[0])


def grad_f_tp6(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] - 1.0, 2.0 * x[1]], dtype=float)


def hess_f_tp6(x: np.ndarray) -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, 2.0]], dtype=float)


def h_tp6(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] + x[1] - 3.0, x[0] - x[1] - 1.0], dtype=float)


def jac_h_tp6(x: np.ndarray) -> np.ndarray:
    return np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float)


def hess_h_tp6(x: np.ndarray) -> List[np.ndarray]:
    return [np.zeros((2, 2), dtype=float), np.zeros((2, 2), dtype=float)]


# ==============================================================================
# TP_9 (Grupo 2 - Restrições de Desigualdade, n = 2)
# f9(x) = 1000*(x2 - x1^2)^2 + (1 - x1)^2
# g1(x) = x1^2 + x2^2 - 1 <= 0
# g2(x) = x1^2 - x2 <= 0
# Pontos iniciais: x0_A = (-1.2, 1.0), x0_B = (1.2, -1.0)
# ==============================================================================

def f_tp9(x: np.ndarray) -> float:
    return float(1000.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2)


def grad_f_tp9(x: np.ndarray) -> np.ndarray:
    df_dx1 = -4000.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0])
    df_dx2 = 2000.0 * (x[1] - x[0] ** 2)
    return np.array([df_dx1, df_dx2], dtype=float)


def hess_f_tp9(x: np.ndarray) -> np.ndarray:
    h11 = -4000.0 * (x[1] - 3.0 * x[0] ** 2) + 2.0
    h12 = -4000.0 * x[0]
    h22 = 2000.0
    return np.array([[h11, h12], [h12, h22]], dtype=float)


def g_tp9(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] ** 2 + x[1] ** 2 - 1.0, x[0] ** 2 - x[1]], dtype=float)


def jac_g_tp9(x: np.ndarray) -> np.ndarray:
    return np.array([[2.0 * x[0], 2.0 * x[1]], [2.0 * x[0], -1.0]], dtype=float)


def hess_g_tp9(x: np.ndarray) -> List[np.ndarray]:
    return [
        np.array([[2.0, 0.0], [0.0, 2.0]], dtype=float),
        np.array([[2.0, 0.0], [0.0, 0.0]], dtype=float),
    ]


# ==============================================================================
# TP_11 (Grupo 2 - Restrições de Desigualdade, n = 2)
# f11(x) = (x1^2 + x1*x2 + x2^2)^2 + sin^2(x1) + cos^2(x2)
# g1(x)  = x1^2 + x2^2 - 1 <= 0
# g2(x)  = 1 - x1 - x2 <= 0
# Pontos iniciais: x0_A = (3.0, 0.1), x0_B = (-3.0, -0.1)
# ==============================================================================

def f_tp11(x: np.ndarray) -> float:
    u = x[0] ** 2 + x[0] * x[1] + x[1] ** 2
    return float(u ** 2 + np.sin(x[0]) ** 2 + np.cos(x[1]) ** 2)


def grad_f_tp11(x: np.ndarray) -> np.ndarray:
    u = x[0] ** 2 + x[0] * x[1] + x[1] ** 2
    u1 = 2.0 * x[0] + x[1]
    u2 = x[0] + 2.0 * x[1]
    df_dx1 = 2.0 * u * u1 + np.sin(2.0 * x[0])
    df_dx2 = 2.0 * u * u2 - np.sin(2.0 * x[1])
    return np.array([df_dx1, df_dx2], dtype=float)


def hess_f_tp11(x: np.ndarray) -> np.ndarray:
    u = x[0] ** 2 + x[0] * x[1] + x[1] ** 2
    u1 = 2.0 * x[0] + x[1]
    u2 = x[0] + 2.0 * x[1]
    h11 = 2.0 * u1 ** 2 + 4.0 * u + 2.0 * np.cos(2.0 * x[0])
    h12 = 2.0 * u1 * u2 + 2.0 * u
    h22 = 2.0 * u2 ** 2 + 4.0 * u - 2.0 * np.cos(2.0 * x[1])
    return np.array([[h11, h12], [h12, h22]], dtype=float)


def g_tp11(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] ** 2 + x[1] ** 2 - 1.0, 1.0 - x[0] - x[1]], dtype=float)


def jac_g_tp11(x: np.ndarray) -> np.ndarray:
    return np.array([[2.0 * x[0], 2.0 * x[1]], [-1.0, -1.0]], dtype=float)


def hess_g_tp11(x: np.ndarray) -> List[np.ndarray]:
    return [
        np.array([[2.0, 0.0], [0.0, 2.0]], dtype=float),
        np.zeros((2, 2), dtype=float),
    ]


# ==============================================================================
# TP_16 (Grupo 3 - Restrições Mistas, n = 4) - Função Singular de Powell
# f16(x) = (x1 + 10*x2)^2 + 5*(x3 - x4)^2 + (x2 - 2*x3)^4 + 10*(x1 - x4)^4
# h1(x)  = x1 + 2*x2 + 3*x3 + 4*x4 - 2 = 0
# g1(x)  = x1^2 + x2^2 - 1 <= 0
# Pontos iniciais: x0_A = (3, -1, 0, 1), x0_B = (-3, 1, 0, -1)
# ==============================================================================

def f_tp16(x: np.ndarray) -> float:
    t1 = x[0] + 10.0 * x[1]
    t2 = x[2] - x[3]
    t3 = x[1] - 2.0 * x[2]
    t4 = x[0] - x[3]
    return float(t1 ** 2 + 5.0 * (t2 ** 2) + (t3 ** 4) + 10.0 * (t4 ** 4))


def grad_f_tp16(x: np.ndarray) -> np.ndarray:
    t1 = x[0] + 10.0 * x[1]
    t2 = x[2] - x[3]
    t3 = x[1] - 2.0 * x[2]
    t4 = x[0] - x[3]
    df_dx1 = 2.0 * t1 + 40.0 * (t4 ** 3)
    df_dx2 = 20.0 * t1 + 4.0 * (t3 ** 3)
    df_dx3 = 10.0 * t2 - 8.0 * (t3 ** 3)
    df_dx4 = -10.0 * t2 - 40.0 * (t4 ** 3)
    return np.array([df_dx1, df_dx2, df_dx3, df_dx4], dtype=float)


def hess_f_tp16(x: np.ndarray) -> np.ndarray:
    t3 = x[1] - 2.0 * x[2]
    t4 = x[0] - x[3]
    a = 120.0 * (t4 ** 2)
    b = 12.0 * (t3 ** 2)
    return np.array(
        [
            [2.0 + a, 20.0, 0.0, -a],
            [20.0, 200.0 + b, -2.0 * b, 0.0],
            [0.0, -2.0 * b, 10.0 + 4.0 * b, -10.0],
            [-a, 0.0, -10.0, 10.0 + a],
        ],
        dtype=float,
    )


def h_tp16(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] + 2.0 * x[1] + 3.0 * x[2] + 4.0 * x[3] - 2.0], dtype=float)


def jac_h_tp16(x: np.ndarray) -> np.ndarray:
    return np.array([[1.0, 2.0, 3.0, 4.0]], dtype=float)


def hess_h_tp16(x: np.ndarray) -> List[np.ndarray]:
    return [np.zeros((4, 4), dtype=float)]


def g_tp16(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] ** 2 + x[1] ** 2 - 1.0], dtype=float)


def jac_g_tp16(x: np.ndarray) -> np.ndarray:
    return np.array([[2.0 * x[0], 2.0 * x[1], 0.0, 0.0]], dtype=float)


def hess_g_tp16(x: np.ndarray) -> List[np.ndarray]:
    H = np.zeros((4, 4), dtype=float)
    H[0, 0] = 2.0
    H[1, 1] = 2.0
    return [H]


# ==============================================================================
# Catálogo dos 4 Problemas Sorteados
# ==============================================================================

SUITE_PROBLEMAS: List[ProblemaRestrito] = [
    ProblemaRestrito(
        codigo="TP_6",
        nome="Quadrática Convexa com Igualdades Lineares",
        grupo="Grupo 1 (Igualdade)",
        dimensao=2,
        f=f_tp6,
        grad_f=grad_f_tp6,
        hess_f=hess_f_tp6,
        h=h_tp6,
        jac_h=jac_h_tp6,
        hess_h=hess_h_tp6,
        g=_sem_restricoes_val,
        jac_g=_sem_restricoes_jac,
        hess_g=_sem_restricoes_hess,
        x0_A=np.array([-4.0, -2.0]),
        x0_B=np.array([4.0, 2.0]),
        pontos_extras={
            "x0_C (Origem)": np.array([0.0, 0.0]),
            "x0_D (Ótimo Irrestrito)": np.array([1.0, 0.0]),
        },
        x_otimo_irrestrito=np.array([1.0, 0.0]),
        f_otimo_irrestrito=-0.5,
        x_otimo_restrito_ref=np.array([2.0, 1.0]),
        f_otimo_restrito_ref=1.0,
        limites_plot=(-4.8, 4.8, -3.0, 4.2),
        descricao_restricoes=[
            "h1(x) = x1 + x2 - 3 = 0",
            "h2(x) = x1 - x2 - 1 = 0",
        ],
    ),
    ProblemaRestrito(
        codigo="TP_9",
        nome="Rosenbrock Estreita (c=1000) com Desigualdades",
        grupo="Grupo 2 (Desigualdade)",
        dimensao=2,
        f=f_tp9,
        grad_f=grad_f_tp9,
        hess_f=hess_f_tp9,
        h=_sem_restricoes_val,
        jac_h=_sem_restricoes_jac,
        hess_h=_sem_restricoes_hess,
        g=g_tp9,
        jac_g=jac_g_tp9,
        hess_g=hess_g_tp9,
        x0_A=np.array([-1.2, 1.0]),
        x0_B=np.array([1.2, -1.0]),
        pontos_extras={
            "x0_C (Interior Viável)": np.array([0.0, 0.5]),
            "x0_D (Distante Inviável)": np.array([-2.0, -1.5]),
        },
        x_otimo_irrestrito=np.array([1.0, 1.0]),
        f_otimo_irrestrito=0.0,
        limites_plot=(-1.5, 1.5, -1.25, 1.5),
        descricao_restricoes=[
            "g1(x) = x1^2 + x2^2 - 1 <= 0",
            "g2(x) = x1^2 - x2 <= 0",
        ],
    ),
    ProblemaRestrito(
        codigo="TP_11",
        nome="Multimodal Trigonométrica-Polinomial com Desigualdades",
        grupo="Grupo 2 (Desigualdade)",
        dimensao=2,
        f=f_tp11,
        grad_f=grad_f_tp11,
        hess_f=hess_f_tp11,
        h=_sem_restricoes_val,
        jac_h=_sem_restricoes_jac,
        hess_h=_sem_restricoes_hess,
        g=g_tp11,
        jac_g=jac_g_tp11,
        hess_g=hess_g_tp11,
        x0_A=np.array([3.0, 0.1]),
        x0_B=np.array([-3.0, -0.1]),
        pontos_extras={
            "x0_C (Interior Viável)": np.array([0.6, 0.6]),
            "x0_D (Eixo Vertical)": np.array([0.0, 2.5]),
        },
        x_otimo_irrestrito=np.array([-0.15543714, 0.69456381]),
        f_otimo_irrestrito=0.77319906,
        limites_plot=(-3.4, 3.4, -1.6, 2.2),
        descricao_restricoes=[
            "g1(x) = x1^2 + x2^2 - 1 <= 0",
            "g2(x) = 1 - x1 - x2 <= 0",
        ],
    ),
    ProblemaRestrito(
        codigo="TP_16",
        nome="Função Singular de Powell (4D) com Restrições Mistas",
        grupo="Grupo 3 (Mistas)",
        dimensao=4,
        f=f_tp16,
        grad_f=grad_f_tp16,
        hess_f=hess_f_tp16,
        h=h_tp16,
        jac_h=jac_h_tp16,
        hess_h=hess_h_tp16,
        g=g_tp16,
        jac_g=jac_g_tp16,
        hess_g=hess_g_tp16,
        x0_A=np.array([3.0, -1.0, 0.0, 1.0]),
        x0_B=np.array([-3.0, 1.0, 0.0, -1.0]),
        pontos_extras={
            "x0_C (Estritamente Viável)": np.array([0.0, 0.0, 0.0, 0.5]),
            "x0_D (Vetor Unitário)": np.array([1.0, 1.0, 1.0, 1.0]),
        },
        x_otimo_irrestrito=np.array([0.0, 0.0, 0.0, 0.0]),
        f_otimo_irrestrito=0.0,
        limites_plot=(-3.4, 3.4, -1.5, 1.5),
        descricao_restricoes=[
            "h1(x) = x1 + 2*x2 + 3*x3 + 4*x4 - 2 = 0",
            "g1(x) = x1^2 + x2^2 - 1 <= 0",
        ],
    ),
]

MAPA_PROBLEMAS: Dict[str, ProblemaRestrito] = {p.codigo: p for p in SUITE_PROBLEMAS}


def verificar_derivadas_analiticas(
    prob: ProblemaRestrito, x: Optional[np.ndarray] = None, eps: float = 1e-6
) -> Dict[str, float]:
    """
    Valida grad_f, hess_f, jac_h, hess_h, jac_g e hess_g contra diferenças finitas centrais.
    Retorna os erros máximos absolutos de cada derivada.
    """
    if x is None:
        # Ponto genérico sem simetrias triviais para testar todos os termos
        rng = np.random.default_rng(42)
        x = np.asarray(prob.x0_A, dtype=float) + rng.uniform(-0.37, 0.43, size=prob.dimensao)
    else:
        x = np.asarray(x, dtype=float)

    n = prob.dimensao
    erros: Dict[str, float] = {}

    # 1. Gradiente de f
    g_num = np.zeros(n)
    for i in range(n):
        e = np.zeros(n)
        e[i] = eps
        g_num[i] = (prob.f(x + e) - prob.f(x - e)) / (2.0 * eps)
    erros["grad_f"] = float(np.max(np.abs(prob.grad_f(x) - g_num)))

    # 2. Hessiana de f
    H_num = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = eps
        H_num[:, i] = (prob.grad_f(x + e) - prob.grad_f(x - e)) / (2.0 * eps)
    erros["hess_f"] = float(np.max(np.abs(prob.hess_f(x) - H_num)))

    # 3. Jacobiana e Hessianas de h
    if prob.n_igualdades > 0:
        Jh_num = np.zeros((prob.n_igualdades, n))
        for i in range(n):
            e = np.zeros(n)
            e[i] = eps
            Jh_num[:, i] = (prob.h(x + e) - prob.h(x - e)) / (2.0 * eps)
        erros["jac_h"] = float(np.max(np.abs(prob.jac_h(x) - Jh_num)))

        Hh_ana = prob.hess_h(x)
        max_err_hh = 0.0
        for j in range(prob.n_igualdades):
            H_j_num = np.zeros((n, n))
            for i in range(n):
                e = np.zeros(n)
                e[i] = eps
                H_j_num[:, i] = (prob.jac_h(x + e)[j] - prob.jac_h(x - e)[j]) / (2.0 * eps)
            max_err_hh = max(max_err_hh, float(np.max(np.abs(Hh_ana[j] - H_j_num))))
        erros["hess_h"] = max_err_hh

    # 4. Jacobiana e Hessianas de g
    if prob.n_desigualdades > 0:
        Jg_num = np.zeros((prob.n_desigualdades, n))
        for i in range(n):
            e = np.zeros(n)
            e[i] = eps
            Jg_num[:, i] = (prob.g(x + e) - prob.g(x - e)) / (2.0 * eps)
        erros["jac_g"] = float(np.max(np.abs(prob.jac_g(x) - Jg_num)))

        Hg_ana = prob.hess_g(x)
        max_err_hg = 0.0
        for j in range(prob.n_desigualdades):
            H_j_num = np.zeros((n, n))
            for i in range(n):
                e = np.zeros(n)
                e[i] = eps
                H_j_num[:, i] = (prob.jac_g(x + e)[j] - prob.jac_g(x - e)[j]) / (2.0 * eps)
            max_err_hg = max(max_err_hg, float(np.max(np.abs(Hg_ana[j] - H_j_num))))
        erros["hess_g"] = max_err_hg

    return erros
