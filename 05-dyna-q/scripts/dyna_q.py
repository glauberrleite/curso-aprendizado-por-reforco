"""Dyna-Q tabular didático: Sutton & Barto (2018), §§ 6.5 e 8.2.

O agente só conhece transições observadas. A geometria pertence ao ambiente.
Recompensa R_{t+1}: consequência da ação A_t, nunca recompensa do estado atual.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from time import perf_counter
import numpy as np


class Labirinto:
    """Grade determinística inspirada no labirinto de S&B, exemplo 8.1.

    Coordenadas (linha, coluna), origem no canto superior esquerdo.
    Ações: 0=cima, 1=direita, 2=baixo, 3=esquerda.
    O único terminal é a saída; não existe limite temporal no MDP.
    """
    linhas, colunas = 6, 9
    inicio = 2 * 9
    objetivo = 8
    paredes = {(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)}
    movimentos = ((-1, 0), (0, 1), (1, 0), (0, -1))
    n_estados, n_acoes = 54, 4

    def passo(self, s: int, a: int) -> tuple[float, int, bool]:
        if s == self.objetivo:
            raise ValueError('Não se executa ação no estado terminal.')
        linha, coluna = divmod(s, self.colunas)
        dl, dc = self.movimentos[a]
        l, c = linha + dl, coluna + dc
        if not (0 <= l < self.linhas and 0 <= c < self.colunas) or (l, c) in self.paredes:
            l, c = linha, coluna
        proximo = l * self.colunas + c
        terminal = proximo == self.objetivo
        return float(terminal), proximo, terminal

    def caminho_minimo(self) -> list[int]:
        """BFS apenas para referência externa; nunca consultada pelo agente."""
        fila = deque([[self.inicio]])
        visitados = {self.inicio}
        while fila:
            caminho = fila.popleft()
            s = caminho[-1]
            if s == self.objetivo:
                return caminho
            for a in range(self.n_acoes):
                _, proximo, _ = self.passo(s, a)
                if proximo not in visitados:
                    visitados.add(proximo)
                    fila.append(caminho + [proximo])
        raise ValueError('A saída não é alcançável.')


def gulosa(Q: np.ndarray, s: int, rng: np.random.Generator) -> int:
    """Desempate uniforme: não privilegiar o primeiro índice da tabela."""
    valores = Q[s]
    candidatos = np.flatnonzero(valores == valores.max())
    return int(candidatos[rng.integers(len(candidatos))])


def atualizar(Q, s, a, R_proximo, s_proximo, terminal, alpha, gamma):
    """Backup de Q-learning, compartilhado por experiência e planejamento."""
    alvo = R_proximo
    if not terminal:
        alvo += gamma * Q[s_proximo].max()
    Q[s, a] += alpha * (alvo - Q[s, a])


class Agente:
    def __init__(self, n_estados, n_acoes, alpha, gamma, epsilon, n, semente):
        if not (0 < alpha <= 1 and 0 <= gamma < 1 and 0 <= epsilon <= 1 and n >= 0):
            raise ValueError('Use 0 < alpha <= 1, 0 <= gamma < 1, 0 <= epsilon <= 1 e n >= 0.')
        self.Q = np.zeros((n_estados, n_acoes))
        self.alpha, self.gamma, self.epsilon, self.n = alpha, gamma, epsilon, n
        # Fluxos separados: planejar não consome números da política de ação.
        fluxo_acao, fluxo_modelo = np.random.SeedSequence(semente).spawn(2)
        self.rng_acao = np.random.default_rng(fluxo_acao)
        self.rng_modelo = np.random.default_rng(fluxo_modelo)
        self.modelo = {}
        self.estados_vistos = []
        self.acoes_vistas = {}
        self.atualizacoes = 0

    def agir(self, s):
        if self.rng_acao.random() < self.epsilon:
            return int(self.rng_acao.integers(self.Q.shape[1]))
        return gulosa(self.Q, s, self.rng_acao)

    def observar(self, s, a, R_proximo, s_proximo, terminal):
        atualizar(self.Q, s, a, R_proximo, s_proximo, terminal, self.alpha, self.gamma)
        self.atualizacoes += 1
        # n=0 é a ablação Q-learning: não precisa construir um modelo inútil.
        if self.n == 0:
            return
        if s not in self.acoes_vistas:
            self.estados_vistos.append(s)
            self.acoes_vistas[s] = []
        if (s, a) not in self.modelo:
            self.acoes_vistas[s].append(a)
        self.modelo[s, a] = (R_proximo, s_proximo, terminal)
        for _ in range(self.n):
            # S&B: sorteia primeiro o estado, depois uma ação vista nele.
            # Não equivale a sortear uniformemente todos os pares (s, a).
            s_modelo = self.estados_vistos[self.rng_modelo.integers(len(self.estados_vistos))]
            acoes = self.acoes_vistas[s_modelo]
            a_modelo = acoes[self.rng_modelo.integers(len(acoes))]
            R_modelo, proximo, fim = self.modelo[s_modelo, a_modelo]
            atualizar(self.Q, s_modelo, a_modelo, R_modelo, proximo, fim, self.alpha, self.gamma)
            self.atualizacoes += 1


def avaliar(Q, ambiente, gamma, semente, repeticoes=5, limite=100):
    """Política gulosa congelada; corte de avaliação não altera o treinamento."""
    rng = np.random.default_rng(semente)
    sucessos, retornos, comprimentos = [], [], []
    for _ in range(repeticoes):
        s, fim = ambiente.inicio, False
        for tamanho in range(1, limite + 1):
            a = gulosa(Q, s, rng)
            _, s, fim = ambiente.passo(s, a)
            if fim:
                break
        sucessos.append(float(fim))
        retornos.append(gamma ** (tamanho - 1) if fim else 0.0)
        comprimentos.append(tamanho)
    return dict(sucesso=float(np.mean(sucessos)), retorno=float(np.mean(retornos)),
                passos_avaliacao=float(np.mean(comprimentos)))


@dataclass
class Config:
    passos: int = 6000
    intervalo: int = 200
    alpha: float = 0.1
    gamma: float = 0.95
    epsilon: float = 0.1
    n: int = 5
    semente: int = 2026


def treinar(config: Config):
    if config.passos <= 0 or config.intervalo <= 0:
        raise ValueError('Passos e intervalo devem ser positivos.')
    ambiente = Labirinto()
    agente = Agente(ambiente.n_estados, ambiente.n_acoes, config.alpha,
                    config.gamma, config.epsilon, config.n, config.semente)
    avaliacoes, episodios = [], []
    s, inicio_episodio, segundos = ambiente.inicio, 0, 0.0

    def registrar(t):
        medidas = avaliar(agente.Q, ambiente, config.gamma,
                          np.random.SeedSequence([config.semente, 8723, t]))
        avaliacoes.append(dict(semente=config.semente, n=config.n, alpha=config.alpha,
                              interacoes=t, atualizacoes=agente.atualizacoes,
                              segundos_treino=segundos, **medidas))

    registrar(0)
    inicio_bloco = perf_counter()
    for t in range(1, config.passos + 1):
        a = agente.agir(s)
        R_proximo, s_proximo, terminal = ambiente.passo(s, a)
        agente.observar(s, a, R_proximo, s_proximo, terminal)
        s = s_proximo
        if terminal:
            episodios.append(dict(semente=config.semente, n=config.n, alpha=config.alpha,
                                   episodio=len(episodios) + 1, interacoes=t,
                                   passos=t-inicio_episodio, completo=1))
            s, inicio_episodio = ambiente.inicio, t
        if t % config.intervalo == 0 or t == config.passos:
            segundos += perf_counter() - inicio_bloco
            registrar(t)
            inicio_bloco = perf_counter()
    if inicio_episodio < config.passos:
        episodios.append(dict(semente=config.semente, n=config.n, alpha=config.alpha,
                               episodio=len(episodios) + 1, interacoes=config.passos,
                               passos=config.passos-inicio_episodio, completo=0))
    return agente, avaliacoes, episodios


def main():
    parser = argparse.ArgumentParser(description='Demonstração de Dyna-Q em labirinto determinístico.')
    parser.add_argument('--n', type=int, default=5, help='Atualizações de planejamento por interação.')
    parser.add_argument('--passos', type=int, default=6000)
    parser.add_argument('--semente', type=int, default=2026)
    args = parser.parse_args()
    _, avaliacoes, _ = treinar(Config(n=args.n, passos=args.passos, semente=args.semente))
    print('Última avaliação (política gulosa, sem aprendizado):', avaliacoes[-1])
    print('Comprimento ótimo calculado por BFS:', len(Labirinto().caminho_minimo()) - 1)


if __name__ == '__main__':
    main()
