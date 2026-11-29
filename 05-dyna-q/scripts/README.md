# Como executar e interpretar os scripts

Use **Python 3.12** (versão testada: 3.12.14), sem GPU. Abra um terminal na pasta `05-dyna-q`, que contém o README principal e o `requirements.txt`. Não é necessário instalar Gymnasium, PyTorch ou uma implementação pronta de RL.

## Instalação em ambiente novo

Windows / PowerShell, sem precisar alterar a política de execução para ativar o ambiente:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/testar.py
.\.venv\Scripts\python.exe scripts/experimento.py --rapido
```

Linux / macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/testar.py
.venv/bin/python scripts/experimento.py --rapido
```

Nos comandos abaixo, `python` representa o executável do ambiente virtual. No PowerShell, substitua por `.\.venv\Scripts\python.exe`; em Linux/macOS, por `.venv/bin/python`. Os scripts também funcionam a partir de outro diretório, desde que o caminho do script esteja correto. As saídas padrão são relativas à localização do próprio material.

## O que executar

| Script | Finalidade | Saída |
|---|---|---|
| `dyna_q.py` | Uma execução didática | Métricas no terminal |
| `experimento.py` | Comparação de quatro configurações | CSVs, metadados e três figuras |
| `varredura.py` | Sensibilidade a α e n | CSVs, metadados e figura de varredura |
| `testar.py` | Oito testes de correção | Relatório de testes no terminal |

### Demonstração individual

```bash
python scripts/dyna_q.py --n 5 --passos 6000 --semente 2026
```

Espere sucesso de avaliação igual a 1, comprimento de 14 passos e retorno próximo de 0,513342 para essa semente e configuração. Essa observação individual não substitui o experimento com várias sementes. O valor ótimo é uma referência externa calculada por busca em largura; o agente não a consulta.

### Reproduzir as figuras e os resultados principais

```bash
python scripts/experimento.py
python scripts/varredura.py
```

O primeiro comando usa 20 sementes, 6.000 interações e n em 0, 5, 20, 50. O segundo usa 20 sementes diferentes, 3.000 interações e α em 0,1; 0,3; 0,5. Ambos têm ε=0,1 e γ=0,95. As execuções incluídas levaram aproximadamente 45 e 72 segundos, respectivamente, até registrar os dados (figuras acrescentam pequeno custo). A máquina do usuário pode ter tempos diferentes.

Resultados esperados do experimento principal:

| n | AUC média | Retorno final médio | Backups por execução |
|---|---:|---:|---:|
| 0 | 0,157530 | 0,427197 | 6.000 |
| 5 | 0,409381 | 0,498327 | 36.000 |
| 20 | 0,427866 | 0,500829 | 126.000 |
| 50 | 0,430608 | 0,500829 | 306.000 |

Esses números correspondem às versões e sementes fixadas, não a uma promessa de desempenho em outro ambiente. A varredura deve apresentar ganho forte ao incluir planejamento e diferença pequena entre os três valores de α. AUC é a área normalizada do retorno de avaliação versus interações, não retorno de treinamento.

### Modos rápidos

```bash
python scripts/experimento.py --rapido
python scripts/varredura.py --rapido
```

Usam cinco sementes. O orçamento é de 2.000 interações no experimento e 1.500 na varredura. As saídas ficam em `execucoes/rapido/`, preservando os resultados completos. Em 2.000 interações, é esperado que Q-learning ainda esteja aprendendo lentamente e que Dyna-Q apresente vantagem visível. Não espere os valores da tabela de 6.000 interações.

### Gerar apenas figuras dos dados existentes

```bash
python scripts/experimento.py --somente-figuras
python scripts/varredura.py --somente-figuras
```

Reutilizam os CSVs. Não executam treinamento, preservam os metadados da coleta e regeneram figuras e resumos. O experimento recupera o desconto usado dos metadados para desenhar a referência ótima.

### Alterar configurações sem sobrescrever a entrega

```bash
python scripts/experimento.py --alpha 0.3 --sementes 10 --passos 4000 --saida execucoes/alpha03
python scripts/varredura.py --alpha 0.1 0.3 0.5 --sementes 5 --saida execucoes/exploracao
```

Use `--help` para conhecer os argumentos. `--n` aceita até quatro valores distintos e deve incluir zero. Sementes são inteiros consecutivos a partir de `--semente`. Não escolha parâmetros depois de olhar os resultados e os apresente como confirmação independente; se fizer seleção, reserve novas sementes para avaliação final.

## Arquivos produzidos e unidades

- `media/labirinto.png`: geometria e trajeto mínimo de referência.
- `media/aprendizado.png`: média e desvio amostral entre sementes, com faixas limitadas ao domínio possível.
- `media/custo.png`: segundos e backups por execução, sob orçamento de experiência igual.
- `media/varredura.png`: AUC média e desvio por combinação de parâmetros.
- `resultados/avaliacoes.csv`: uma linha por semente, n e checkpoint. `sucesso` é fração de cinco trajetórias concluídas; `retorno` é o retorno descontado médio; `passos_avaliacao` inclui falhas com corte em 100.
- `resultados/episodios.csv`: comprimentos de treinamento e indicador `completo`. Um episódio interrompido pelo orçamento tem `completo=0`.
- `resultados/resumo.csv`: estatísticas do experimento principal.
- `resultados/varredura_execucoes.csv`: AUC, retorno final e tempo por execução da varredura.
- `resultados/varredura_resumo.csv`: médias e desvios agregados.
- `resultados/*metadados.json`: configuração, sementes e tempo da coleta.

A avaliação não altera Q nem o estado dos geradores de treinamento. Tempos variam entre execuções e não fazem parte da igualdade numérica esperada. Não há pesos de redes para carregar: o treinamento tabular completo já é curto.
