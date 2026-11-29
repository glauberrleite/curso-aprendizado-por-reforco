"""Experimento reproduzível: Q-learning (n=0) versus Dyna-Q."""
import argparse
import csv
import json
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dyna_q import Config, Labirinto, treinar

RAIZ = Path(__file__).resolve().parents[1]
CORES = ['#566573', '#087e8b', '#b3541e', '#6c49a4']
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 140})


def salvar_csv(caminho, linhas):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open('w', newline='', encoding='utf-8') as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        writer.writeheader()
        writer.writerows(linhas)


def ler_csv(caminho):
    with caminho.open(encoding='utf-8') as arquivo:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(arquivo)]


def matriz(linhas, n, campo):
    sementes = sorted({row['semente'] for row in linhas if row['n'] == n})
    return np.array([[row[campo] for row in linhas if row['n'] == n and row['semente'] == s]
                     for s in sementes])


def nome(n):
    return 'Q-learning (n=0)' if n == 0 else f'Dyna-Q (n={int(n)})'


def figuras(linhas, destino, gamma=.95):
    destino.mkdir(parents=True, exist_ok=True)
    ns = sorted({int(row['n']) for row in linhas})
    x = sorted({row['interacoes'] for row in linhas})
    otimo = len(Labirinto().caminho_minimo()) - 1
    retorno_otimo = gamma ** (otimo - 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout='constrained')
    for n, cor in zip(ns, CORES):
        for ax, campo, limites in zip(axes, ['retorno', 'passos_avaliacao'], [(0, retorno_otimo), (otimo, 100)]):
            dados = matriz(linhas, n, campo)
            media, desvio = dados.mean(axis=0), dados.std(axis=0, ddof=1)
            ax.plot(x, media, color=cor, label=nome(n), lw=2)
            ax.fill_between(x, np.clip(media-desvio, *limites), np.clip(media+desvio, *limites),
                            color=cor, alpha=.12)
            ax.set_xlabel('Interações de treinamento com o ambiente')
            ax.grid(alpha=.2)
    axes[0].axhline(retorno_otimo, color='#222222', ls=':', label='Retorno ótimo (BFS)')
    axes[0].set(title='Qualidade da política gulosa', ylabel='Retorno descontado na avaliação')
    axes[1].set(title='Comprimento avaliado (falha = 100 passos)', ylabel='Passos até a saída ou o corte')
    axes[1].axhline(otimo, color='#222222', ls=':', label=f'Caminho mínimo: {otimo}')
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.suptitle('Planejamento e eficiência de amostras · média ± 1 desvio-padrão entre sementes', fontsize=12)
    fig.savefig(destino/'aprendizado.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    resumo = []
    for i, (n, cor) in enumerate(zip(ns, CORES)):
        tempos = matriz(linhas, n, 'segundos_treino')[:, -1]
        axes[0].bar(i, tempos.mean(), yerr=tempos.std(ddof=1), capsize=4, color=cor)
        atualizacoes = matriz(linhas, n, 'atualizacoes')[:, -1]
        axes[1].bar(i, atualizacoes.mean(), color=cor)
        retornos = matriz(linhas, n, 'retorno')
        # Área normalizada pela extensão do eixo; não é média por episódio.
        auc = np.trapezoid(retornos, np.array(x), axis=1) / x[-1]
        resumo.append(dict(n=n, sementes=len(tempos), interacoes=int(x[-1]),
                           atualizacoes=int(atualizacoes[0]),
                           tempo_medio=float(tempos.mean()), tempo_dp=float(tempos.std(ddof=1)),
                           retorno_final=float(retornos[:, -1].mean()),
                           retorno_final_dp=float(retornos[:, -1].std(ddof=1)),
                           auc=float(auc.mean()), auc_dp=float(auc.std(ddof=1))))
    for ax in axes:
        ax.set_xticks(range(len(ns)), [f'n={n}' for n in ns])
        ax.grid(axis='y', alpha=.2)
    axes[0].set(title='Tempo de treinamento · média ± desvio', ylabel='Segundos (avaliação excluída)')
    axes[1].set(title='Custo exato de atualizações', ylabel='Backups de Q por execução')
    fig.suptitle(f'Mesmo orçamento: {int(x[-1]):,} interações por execução'.replace(',', '.'), fontsize=12)
    fig.savefig(destino/'custo.png')
    plt.close(fig)
    return resumo


def figura_labirinto(destino):
    ambiente = Labirinto()
    fig, ax = plt.subplots(figsize=(8, 4.6), layout='constrained')
    grade = np.zeros((ambiente.linhas, ambiente.colunas))
    for l, c in ambiente.paredes:
        grade[l, c] = 1
    ax.imshow(grade, cmap='Greys', vmin=0, vmax=1, interpolation='nearest')
    caminho = ambiente.caminho_minimo()
    pontos = [divmod(s, ambiente.colunas) for s in caminho]
    ax.plot([c for l, c in pontos], [l for l, c in pontos], color='#087e8b', lw=3,
            label=f'Referência BFS: {len(caminho)-1} passos')
    for s, texto in [(ambiente.inicio, 'S'), (ambiente.objetivo, 'G')]:
        l, c = divmod(s, ambiente.colunas)
        ax.text(c, l, texto, ha='center', va='center', fontsize=15, weight='bold',
                bbox=dict(boxstyle='circle,pad=0.2', fc='#f4c95d', ec='none'))
    ax.set_xticks(np.arange(-.5, ambiente.colunas), minor=True)
    ax.set_yticks(np.arange(-.5, ambiente.linhas), minor=True)
    ax.grid(which='minor', color='#b9c2c9', lw=.7)
    ax.tick_params(which='minor', bottom=False, left=False)
    ax.set(title='Ambiente determinístico · quatro ações por célula livre', xlabel='Coluna', ylabel='Linha')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12))
    destino.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino/'labirinto.png')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sementes', type=int, default=20)
    parser.add_argument('--semente', type=int, default=2026)
    parser.add_argument('--passos', type=int, default=6000)
    parser.add_argument('--intervalo', type=int, default=200)
    parser.add_argument('--n', type=int, nargs='+', default=[0, 5, 20, 50])
    parser.add_argument('--alpha', type=float, default=.1)
    parser.add_argument('--gamma', type=float, default=.95)
    parser.add_argument('--epsilon', type=float, default=.1)
    parser.add_argument('--rapido', action='store_true', help='5 sementes e 2000 interações; diretório separado.')
    parser.add_argument('--saida', type=Path)
    parser.add_argument('--somente-figuras', action='store_true', help='Lê CSV já existente, sem treinar novamente.')
    args = parser.parse_args()
    if args.rapido:
        args.sementes, args.passos = 5, 2000
    if args.sementes < 5 or 0 not in args.n or len(set(args.n)) != len(args.n) or len(args.n) > 4:
        parser.error('Use pelo menos 5 sementes, inclua n=0 e escolha até 4 valores distintos de n.')
    destino = args.saida or (RAIZ/'execucoes'/'rapido' if args.rapido else RAIZ)
    dados = destino/'resultados'
    if args.somente_figuras:
        linhas = ler_csv(dados/'avaliacoes.csv')
        args.gamma = json.loads((dados/'metadados.json').read_text(encoding='utf-8'))['configuracoes'][0]['gamma']
    else:
        inicio = perf_counter()
        linhas, episodios = [], []
        configs = []
        for n in args.n:
            for i in range(args.sementes):
                config = Config(passos=args.passos, intervalo=args.intervalo, alpha=args.alpha,
                                gamma=args.gamma, epsilon=args.epsilon, n=n, semente=args.semente+i)
                _, av, ep = treinar(config)
                linhas.extend(av)
                episodios.extend(ep)
                configs.append(asdict(config))
            print(f'Concluído n={n}: {args.sementes} sementes.', flush=True)
        salvar_csv(dados/'avaliacoes.csv', linhas)
        salvar_csv(dados/'episodios.csv', episodios)
        meta = dict(configuracoes=configs, segundos_totais=perf_counter()-inicio,
                    python=platform.python_version(), plataforma=platform.platform(),
                    numpy=np.__version__, matplotlib=matplotlib.__version__,
                    avaliacao=dict(repeticoes=5, limite=100, epsilon=0,
                                   faixa='desvio-padrão amostral entre sementes'),
                    custo='tempo de treinamento exclui avaliações; inclui seleção, modelo e reinícios')
        (dados/'metadados.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    resumo = figuras(linhas, destino/'media', args.gamma)
    figura_labirinto(destino/'media')
    salvar_csv(dados/'resumo.csv', resumo)
    print('Arquivos salvos em:', destino.resolve())
    for linha in resumo:
        print(f"n={linha['n']}: AUC={linha['auc']:.4f}; retorno final={linha['retorno_final']:.4f}; tempo={linha['tempo_medio']:.3f}s")


if __name__ == '__main__':
    main()
