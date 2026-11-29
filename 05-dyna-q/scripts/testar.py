"""Verificações matemáticas e de reprodutibilidade, sem bibliotecas de teste extras."""
import unittest
import numpy as np
from dyna_q import Agente, Config, Labirinto, atualizar, avaliar, treinar


class TestesDyna(unittest.TestCase):
    def test_terminal_nao_faz_bootstrap(self):
        Q = np.full((2, 4), 100.0)
        Q[0, 0] = 0
        atualizar(Q, 0, 0, 1, 1, True, .5, .95)
        self.assertEqual(Q[0, 0], .5)

    def test_alvo_nao_terminal_calculado_a_mao(self):
        Q = np.array([[1., 0.], [2., 3.]])
        atualizar(Q, 0, 0, 2., 1, False, .2, .9)
        self.assertAlmostEqual(Q[0, 0], 1 + .2*(2 + .9*3 - 1))

    def test_colisoes_e_menor_caminho(self):
        env = Labirinto()
        self.assertEqual(env.passo(19, 1), (0., 19, False))
        self.assertEqual(env.passo(0, 0), (0., 0, False))
        self.assertEqual(env.passo(17, 0), (1., 8, True))
        # Desvio mínimo: duas linhas para baixo, oito colunas à direita,
        # quatro linhas para cima. A parede em (4,5) exige subir antes dela.
        self.assertEqual(len(env.caminho_minimo()) - 1, 14)

    def test_modelo_apenas_experiencia_observada(self):
        a = Agente(3, 2, .5, .95, .1, 5, 42)
        a.observar(0, 1, 1, 2, True)
        self.assertEqual(set(a.modelo), {(0, 1)})
        self.assertEqual(a.atualizacoes, 6)
        # Uma atualização real e cinco planejadas sobre a mesma transição.
        self.assertAlmostEqual(a.Q[0, 1], 1 - .5**6)
        self.assertEqual(a.Q[0, 0], 0)

    def test_n_zero_equivale_q_learning(self):
        env = Labirinto()
        a = Agente(54, 4, .3, .95, .1, 0, 123)
        Q = np.zeros_like(a.Q)
        s = env.inicio
        rng = np.random.default_rng(12)
        for _ in range(1000):
            acao = int(rng.integers(4))
            R, proximo, terminal = env.passo(s, acao)
            alvo = R if terminal else R + .95*max(Q[proximo])
            Q[s, acao] += .3*(alvo-Q[s, acao])
            a.observar(s, acao, R, proximo, terminal)
            s = env.inicio if terminal else proximo
        np.testing.assert_array_equal(a.Q, Q)
        self.assertEqual(a.atualizacoes, 1000)
        self.assertEqual(a.modelo, {})

    def test_avaliacao_nao_altera_q(self):
        Q = np.zeros((54, 4))
        anterior = Q.copy()
        avaliar(Q, Labirinto(), .95, 42)
        np.testing.assert_array_equal(Q, anterior)

    def test_reprodutibilidade_e_frequencia_avaliacao(self):
        a, av, _ = treinar(Config(passos=500, intervalo=100, n=5, semente=42))
        b, bv, _ = treinar(Config(passos=500, intervalo=100, n=5, semente=42))
        c, _, _ = treinar(Config(passos=500, intervalo=250, n=5, semente=42))
        np.testing.assert_array_equal(a.Q, b.Q)
        np.testing.assert_array_equal(a.Q, c.Q)
        for x, y in zip(av, bv):
            self.assertEqual({k:v for k,v in x.items() if k != 'segundos_treino'},
                             {k:v for k,v in y.items() if k != 'segundos_treino'})

    def test_solucao_comparada_a_oraculo_bfs(self):
        _, av, _ = treinar(Config(passos=6000, n=5, semente=2026))
        comprimento = len(Labirinto().caminho_minimo()) - 1
        self.assertEqual(av[-1]['passos_avaliacao'], comprimento)
        self.assertAlmostEqual(av[-1]['retorno'], .95**(comprimento-1))


if __name__ == '__main__':
    unittest.main(verbosity=2)
