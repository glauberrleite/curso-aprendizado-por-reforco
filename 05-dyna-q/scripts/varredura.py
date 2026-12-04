"""Varredura de alpha e n; AUC de retorno versus interações reais."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from dyna_q import Config, treinar
from experimento import RAIZ, CORES, plt, salvar_csv, ler_csv, nome


def figuras(linhas, destino):
    alphas = sorted({row['alpha'] for row in linhas})
    ns = sorted({int(row['n']) for row in linhas})
    fig, ax = plt.subplots(figsize=(8, 4.7), layout='constrained')
    resumo = []
    for n, cor in zip(ns, CORES):
        medias, desvios = [], []
        for alpha in alphas:
            auc = np.array([row['auc'] for row in linhas if row['n'] == n and row['alpha'] == alpha])
            medias.append(auc.mean())
            desvios.append(auc.std(ddof=1))
            resumo.append(dict(n=n, alpha=alpha, sementes=len(auc), auc=float(auc.mean()), auc_dp=float(auc.std(ddof=1))))
        ax.errorbar(alphas, medias, yerr=desvios, color=cor, label=nome(n), marker='o', capsize=4)
    ax.set(xlabel='Tamanho do passo α', ylabel='AUC normalizada do retorno avaliado',
           title='Sensibilidade a α e planejamento · média ± 1 desvio-padrão')
    ax.grid(alpha=.2)
    ax.legend(fontsize=9)
    destino.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino/'varredura.png')
    plt.close(fig)
    return resumo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sementes', type=int, default=20)
    parser.add_argument('--semente', type=int, default=3026, help='Sementes diferentes do experimento principal.')
    parser.add_argument('--passos', type=int, default=3000)
    parser.add_argument('--alpha', nargs='+', type=float, default=[.1, .3, .5])
    parser.add_argument('--n', nargs='+', type=int, default=[0, 5, 20, 50])
    parser.add_argument('--rapido', action='store_true')
    parser.add_argument('--saida', type=Path)
    parser.add_argument('--somente-figuras', action='store_true')
    args = parser.parse_args()
    if args.rapido:
        args.sementes, args.passos = 5, 1500
    if args.sementes < 5 or 0 not in args.n or len(args.n) > 4 or len(set(args.n)) != len(args.n):
        parser.error('Use pelo menos 5 sementes, inclua n=0 e até 4 valores distintos de n.')
    if len(set(args.alpha)) != len(args.alpha):
        parser.error('Não repita valores de alpha.')
    destino = args.saida or (RAIZ/'execucoes'/'rapido' if args.rapido else RAIZ)
    dados = destino/'resultados'
    if args.somente_figuras:
        linhas = ler_csv(dados/'varredura_execucoes.csv')
    else:
        inicio = perf_counter()
        linhas = []
        for alpha in args.alpha:
            for n in args.n:
                for i in range(args.sementes):
                    _, avaliacoes, _ = treinar(Config(alpha=alpha, n=n, semente=args.semente+i, passos=args.passos))
                    x = np.array([row['interacoes'] for row in avaliacoes])
                    y = np.array([row['retorno'] for row in avaliacoes])
                    linhas.append(dict(alpha=alpha, n=n, semente=args.semente+i,
                                       auc=float(np.trapezoid(y, x)/args.passos),
                                       retorno_final=y[-1], segundos_treino=avaliacoes[-1]['segundos_treino']))
                print(f'Concluído alpha={alpha}, n={n}.', flush=True)
        salvar_csv(dados/'varredura_execucoes.csv', linhas)
        meta = dict(sementes=args.sementes, semente_base=args.semente, passos=args.passos,
                    alphas=args.alpha, ns=args.n, intervalo=200, gamma=.95, epsilon=.1,
                    segundos_totais=perf_counter()-inicio)
        (dados/'varredura_metadados.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    salvar_csv(dados/'varredura_resumo.csv', figuras(linhas, destino/'media'))
    print('Varredura salva em:', destino.resolve())


if __name__ == '__main__':
    main()
