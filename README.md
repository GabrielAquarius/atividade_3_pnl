# 3º Projeto Computacional de Programação Não-Linear (UFC)

**Disciplina:** Programação Não-Linear — Bacharelado em Ciência de Dados (UFC)  
**Professor:** Ricardo Coelho  
**Dupla (Graduação):** Gabriel Loiola de Alencar Dantas e Luiza Isabelle da Silva Nepomuceno  
**Matrículas:** `564767` e `567128`

---

## Escopo Sorteado

- **Problemas de Teste (4 problemas / 40 experimentos centrais):**
  - **Grupo 1 (Igualdade):** `TP_6` ($n = 2$)
  - **Grupo 2 (Desigualdade):** `TP_9` ($n = 2$) e `TP_11` ($n = 2$)
  - **Grupo 3 (Mistas):** `TP_16` ($n = 4$, Função Singular de Powell)
- **Métodos de Otimização Restrita:**
  1. **Penalidade Quadrática Exterior** com $\mu_0 = 1{,}0$ e três taxas de atualização: $\gamma \in \{2, 10, 50\}$.
  2. **Lagrangeano Aumentado (Hestenes-Powell / Powell-Rockafellar)** com $\rho_0 = 1{,}0$, atualização explícita de $(\lambda^{(k)}, \mu^{(k)})$ e regra $\rho_{k+1} = 10\rho_k$ quando $r(x_{k+1}) > 0{,}25\, r(x_k)$.
  3. **Solver Profissional (Validação):** `scipy.optimize.minimize` com `SLSQP` (e validação cruzada com `trust-constr`).
- **Subproblema Irrestrito e Buscas Lineares 1D (reaproveitados/expandidos da Atividade 2):**
  - BFGS implementado do zero (`bfgs_proprio`) com busca linear configurável dentre os 3 métodos sorteados:
    - `interpolacao` (GrupoBM — Interpolação Quadrática/Cúbica com Wolfe Forte)
    - `bissecao` (GrupoAM — Bisseção com Wolfe Forte)
    - `armijo` (GrupoCM — Regra de Armijo / Backtracking)
  - Opções adicionais de subsolver interno: `scipy_bfgs` e `sr1` (reaproveitado da Atividade 2).

---

## Estrutura dos Arquivos

| Arquivo | Função |
|---|---|
| `problemas_restritos.py` | Definição analítica ($f, \nabla f, \nabla^2 f, h, J_h, \nabla^2 h, g, J_g, \nabla^2 g$), pontos $x_A^0, x_B^0$, pontos extras de robustez e verificador por diferenças finitas. |
| `buscas_e_irrestritos.py` | Buscas lineares 1D (Armijo, Bisseção, Interpolação Quadrática/Cúbica) e resolvedores internos (`bfgs_proprio`, `sr1`, `scipy_bfgs`). |
| `metodos_restritos.py` | Penalidade Quadrática Exterior, Lagrangeano Aumentado, Solver Profissional (`SLSQP` / `trust-constr`) e cálculo do condicionamento espectral $\kappa$. |
| `graficos.py` | Geração dos gráficos obrigatórios **G.1** (trajetórias 2D / projeções 4D), **G.2** ($\log_{10} r(x_k)$) e **G.3** ($\kappa(\nabla^2 P)$ e $\kappa(\nabla^2 \mathcal{L}_A)$) em PNG (300 dpi) e PDF vetorial para Overleaf. |
| `main.py` | Executor completo dos 40 experimentos, testes de robustez, interface CLI e exportação de CSV, JSON e tabelas LaTeX (`booktabs`). |
| `verificar_projeto.py` | Suite automatizada de validação matemática (derivadas analíticas, funções auxiliares, buscas lineares e concordância KKT). |

---

## Manual de Uso (Execução no `.venv`)

### 1. Instalar dependências (caso o ambiente ainda esteja limpo)
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Executar a suite completa (40 experimentos + robustez + gráficos + tabelas LaTeX)
```powershell
.\.venv\Scripts\python.exe main.py
```

### 3. Executar verificações matemáticas automatizadas
```powershell
.\.venv\Scripts\python.exe verificar_projeto.py
```

### 4. Exemplos de execução parametrizada (CLI)
```powershell
# Apenas um problema e um ponto inicial
.\.venv\Scripts\python.exe main.py --problema TP_9 --ponto xA

# Testar ponto inicial personalizado em um método específico
.\.venv\Scripts\python.exe main.py --problema TP_11 --x0 "0.5,0.5" --metodo penalidade --gamma 10

# Trocar o resolvedor interno ou a busca linear 1D
.\.venv\Scripts\python.exe main.py --problema TP_16 --subsolver scipy_bfgs --sem-graficos
.\.venv\Scripts\python.exe main.py --problema TP_6 --busca-linear bissecao --sem-graficos

# Verificar todas as derivadas analíticas contra diferenças finitas
.\.venv\Scripts\python.exe main.py --verificar-derivadas
```

---

## Saídas Geradas em `resultados/`

- `resultados/resumo_experimentos.csv` — Resumo tabular de todos os experimentos principais ($x_A^0$ e $x_B^0$).
- `resultados/robustez_pontos_extras.csv` — Resultados nos pontos iniciais extras ($x_C^0, x_D^0$).
- `resultados/tabelas_latex.tex` — Tabelas `booktabs` prontas para uso direto no Overleaf.
- `resultados/resultados_completos.json` — Históricos completos de iterações $\{x_k\}$, $r(x_k)$, $\|\nabla_x \mathcal{L}\|$, multiplicadores e $\kappa$.
- `resultados/figuras/` — Gráficos **G.1**, **G.2** e **G.3** de cada cenário em `.png` (300 dpi) e `.pdf` (vetorial).
