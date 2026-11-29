# Dyna-Q: aprender com experiências reais e reutilizá-las para planejar

Autoria: Matheus Rodrigues, com assistência de IA declarada ao final · 2026 · PPGI071 — Aprendizado por Reforço, UFAL.

Referência principal: Sutton e Barto (2018), §§ 6.5, 8.1–8.3. Tema A7 da avaliação.

## Motivação

Um robô precisa encontrar a saída de um labirinto. Experimentar uma ação consome tempo, energia e, eventualmente, desgaste. Depois de descobrir que uma ação leva de determinada posição a outra, seria desperdício exigir uma nova interação física toda vez que essa informação pudesse melhorar uma decisão. Podemos guardar a experiência e utilizá-la novamente para atualizar nossas estimativas.

A ideia central desta aula é: **o planejamento reutiliza um modelo aprendido para trocar computação adicional por menor necessidade de interação com o ambiente**. O ganho precisa ser medido em interações, separadamente do custo computacional. Um método pode aprender com menos experiência e ainda consumir mais tempo de processamento.

A aula 02 mostrou como aprender valores de ações com recompensas amostradas. No labirinto, entretanto, a ação também muda as oportunidades futuras. Precisamos da formulação sequencial da aula 03. O Q-learning tabular será nossa ponte: ele aprende diretamente com transições. Dyna-Q acrescenta a aprendizagem de um modelo e atualizações baseadas nesse modelo [1, §§ 6.5, 8.2].

O experimento pergunta: **mantendo o orçamento de interações, quantas atualizações de planejamento ajudam a aprender a chegar à saída?** Não buscamos recordes, nem supomos que planejar sempre seja vantajoso.

## Onde isto se encaixa

### Classificação e ligação com a disciplina

| Eixo | Classificação | Justificativa |
|---|---|---|
| Representação | Tabular | `Q[s, a]` contém um número por par estado–ação. |
| Modelo | Model-based, integrado ao aprendizado direto | Um modelo é aprendido da experiência e consultado durante o planejamento. |
| Política | Off-policy | O comportamento explora; o alvo usa o valor da ação gulosa. |
| Objetivo | Controle | Buscamos melhorar a política, não apenas avaliar uma política fixa. |
| Tarefa | Episódica | A saída encerra o episódio. |

A aula 01 apresenta retorno, valores, aprendizado por diferenças temporais no jogo da velha e a possibilidade de um modelo. A aula 02 fornece a atualização incremental e a exploração ε-gulosa. A aula 03 fornece MDPs e Bellman. A aula 04 discute simulação barata e alvos construídos pelo próprio agente [2]. Não presumimos que as aulas 01–03 tenham desenvolvido integralmente Q-learning: sua versão tabular é introduzida aqui como pré-requisito.

### Genealogia: o que muda na atualização?

Nos bandits, a estimativa da ação é corrigida pela diferença entre recompensa e estimativa [2, aula 02]:

$$
Q_{t+1}(A_t)=Q_t(A_t)+\alpha[R_{t+1}-Q_t(A_t)].
$$

No Q-learning, acrescentamos o estado e uma estimativa do melhor retorno futuro [1, § 6.5]:

$$
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha
[R_{t+1}+\gamma\max_a Q(S_{t+1},a)-Q(S_t,A_t)].
$$

Na atualização de planejamento de Dyna-Q, trocamos a origem da transição por uma consulta ao modelo [1, § 8.2]:

$$
Q(\tilde s,\tilde a)\leftarrow Q(\tilde s,\tilde a)+\alpha
[\tilde r+\gamma\max_a Q(\tilde s',a)-Q(\tilde s,\tilde a)].
$$

Os símbolos com til representam uma transição armazenada, não uma nova observação no instante físico atual. Em ambas as atualizações, o termo futuro é zero quando o próximo estado é terminal. **O planejamento reutiliza o mesmo operador de atualização; a novidade é aprender e consultar o modelo.**

### Símbolos e tradução

O pseudocódigo de Dyna-Q no livro abrevia a transição por `S, A, R, S'`. Explicitemos os índices usados na disciplina:

| Livro/abreviação | Notação adotada | Código ou significado |
|---|---|---|
| `S`, `A` | $S_t,A_t$, ou $s,a$ em uma consulta | `s`, `a` |
| `R`, `S'` | $R_{t+1},S_{t+1}$ | `R_proximo`, `s_proximo` |
| `Model(S,A)` | $\operatorname{Modelo}(s,a)$ | `modelo[s, a]` |
| `Q(S,A)` | $Q(s,a)$ | `Q[s, a]`, estimativa de ação–valor |
| Retorno | $G_t$ | Soma descontada das recompensas futuras |
| Política | $\pi(a\mid s)$ | Distribuição de escolha da ação |
| Valores teóricos | $v_\pi(s),q_\pi(s,a)$ | Esperanças do retorno, diferentes das estimativas |
| Parâmetros | $\gamma,\alpha,\varepsilon$ | `gamma`, `alpha`, `epsilon` |
| Planejamento | $n$ | `n`, número de backups extras por interação |

No controle, `Q` busca aproximar $q_*$; não representa necessariamente o valor da política exploratória atual. Em linguagem de controle, estado e entrada poderiam ser chamados de $x$ e $u$, mas mantemos $s$ e $a$.

### Hipóteses

Usamos um MDP finito, com estado observável, dinâmica estacionária e determinística, recompensas limitadas e desconto menor que um. A propriedade de Markov significa que o estado atual contém a informação necessária para prever a próxima transição condicionada à ação. Estacionariedade é uma hipótese adicional: Markov, isoladamente, não proíbe uma dinâmica dependente do tempo.

A exploração deve permitir visitar os pares relevantes. As garantias assintóticas usuais de Q-learning requerem condições de visitação e de passos cuja soma diverge e cuja soma dos quadrados converge, para cada par; o nosso passo constante favorece uma demonstração de horizonte finito e não prova convergência exata [1, § 6.5]. Tampouco há melhora garantida a cada backup. Se o estado omitir informação importante, ou o modelo representar mal a dinâmica, o planejamento pode repetir erros.

## A ideia e a formalização

Uma experiência tem dois usos: corrigir `Q` e ensinar ao modelo o resultado da ação. Depois, enquanto não há outra interação, consultamos experiências modeladas e corrigimos outros valores. Aqui, o modelo determinístico guarda a última transição observada, incluindo a terminação [1, § 8.2].

Antes da regra de atualização, precisamos definir o alvo. Denote por $d$ o indicador de que a transição chegou ao terminal. A expressão por casos evita calcular um máximo desnecessário no terminal:

$$
y=\begin{cases}
R_{t+1},&d=1,\\
R_{t+1}+\gamma\max_aQ(S_{t+1},a),&d=0.
\end{cases}
$$

O erro temporal compara esse alvo com a estimativa anterior:

$$
\delta_t=y-Q(S_t,A_t).
$$

Atualizamos apenas o par visitado, dando um passo na direção do alvo:

$$
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha\delta_t.
$$

Se a recompensa terminal é um, a descoberta da saída primeiro altera o valor da ação que chegou até ela. Backups posteriores de transições predecessoras podem propagar essa informação para estados distantes. A ordem aleatória do planejamento não garante propagação imediata; aumenta as oportunidades de fazê-la sem repetir deslocamentos.

Por exemplo, suponha que um sucessor tenha valor máximo um, a recompensa intermediária seja zero e a estimativa atual seja zero. Com desconto 0,95 e passo 0,1, um backup produz valor 0,095. Essa conta mostra por que planejar pode espalhar informação útil e por que o tamanho do passo influencia a velocidade. Antes de descobrir qualquer recompensa, todas as tabelas começam em zero: repetir transições de recompensa zero não cria informação sobre a saída.

## Pseudocódigo

A sequência abaixo corresponde à implementação; o sorteio em duas etapas segue o pseudocódigo tabular de Sutton e Barto [1, § 8.2].

```text
Inicialize Q(s,a) = 0, Modelo vazio e conjuntos de visitas vazios.
Inicie S_t no ponto de partida.
Enquanto houver orçamento de interações:
    Escolha A_t por ε-guloso em Q(S_t, ·), com desempate uniforme.
    Execute A_t e observe R_{t+1}, S_{t+1}, terminal.
    Faça o backup de Q-learning com essa transição.
    Se n > 0:
        Armazene Modelo(S_t,A_t) = (R_{t+1},S_{t+1},terminal).
        Registre o estado e a ação como visitados.
        Repita n vezes:
            Sorteie uniformemente um estado já visitado.
            Sorteie uniformemente uma ação já executada nesse estado.
            Consulte a transição no Modelo.
            Faça o mesmo backup de Q-learning.
    Se terminal, reinicie no ponto de partida; senão, avance para S_{t+1}.
```

Quando `n=0`, recuperamos Q-learning e dispensamos o armazenamento do modelo. O orçamento interrompe a coleta, mas não transforma artificialmente o último estado em terminal.

## Implementação: decisões que fazem diferença

O arquivo `scripts/dyna_q.py` contém ambiente, agente, backup, avaliação e treinamento. NumPy fornece tabelas e números aleatórios; não implementa o algoritmo por nós. Matplotlib é usado apenas na geração das figuras. Não há rede neural, biblioteca de agentes prontos ou necessidade de GPU.

O modelo é um dicionário indexado por `(s, a)`. Listas registram estados e ações observados. Sortear um estado e depois uma ação não equivale a sortear uniformemente todos os pares: estados com diferentes números de ações observadas recebem pesos diferentes nessas duas estratégias. Escolhemos explicitamente a primeira.

A política tem probabilidade ε de sortear qualquer ação, inclusive uma gulosa. No restante, escolhe uniformemente entre os máximos. Usar apenas o primeiro índice de `argmax` introduziria um viés geométrico quando todos os valores fossem iguais.

Separaram-se os geradores aleatórios de comportamento, planejamento e avaliação. Assim, aumentar a frequência de avaliação não muda o aprendizado. A mesma semente entre métodos não significa trajetórias idênticas: políticas diferentes naturalmente visitam estados diferentes.

A avaliação congela `Q` e usa política gulosa em cinco trajetórias por checkpoint. Empates continuam aleatórios. Um corte de 100 passos evita avaliações intermináveis, sem gerar transições de treinamento. Falhas recebem retorno observado zero e comprimento limitado a 100; portanto, esse comprimento não é o tempo médio irrestrito até a saída.

O ambiente de treinamento não tem esse limite artificial. A saída termina o episódio; o esgotamento do orçamento apenas censura o último episódio. `episodios.csv` registra `completo=0` nesse caso, para evitar tratá-lo como sucesso.

## Experimento: planejamento economiza interações?

### Ambiente e protocolo

A grade abaixo é inspirada no labirinto do exemplo 8.1 de Sutton e Barto [1, § 8.2]. O agente inicia em S e termina em G. Há quatro movimentos; paredes e bordas mantêm o estado. A recompensa é um na chegada e zero nas demais transições.

![Labirinto e caminho mínimo de referência](media/labirinto.png)

Uma busca em largura calcula externamente o caminho mínimo de 14 passos. O agente não acessa essa solução, o mapa completo nem o algoritmo de busca. Como a recompensa chega na 14ª transição, o retorno ótimo desde o início é $0{,}95^{13}$, aproximadamente 0,5133.

Comparamos `n` igual a 0, 5, 20 e 50, com 20 sementes, de 2026 a 2045. Cada execução recebe 6.000 interações, com α=0,1, γ=0,95 e ε=0,1. Avaliamos inicialmente e a cada 200 interações. O eixo horizontal comum permite comparar a mesma quantidade de experiência.

As faixas mostram um desvio-padrão amostral **entre sementes**, depois de calcular a média das cinco avaliações de cada semente. Não são intervalos de confiança; os limites visuais são cortados ao domínio possível. Não confundimos 100 trajetórias avaliadas com 100 treinamentos independentes.

### Resultados medidos

![Curvas de aprendizado e variabilidade](media/aprendizado.png)

| Planejamento | AUC média ± DP | Retorno final médio ± DP | Tempo médio de treino (s) |
|---|---:|---:|---:|
| n=0 | 0,1575 ± 0,0909 | 0,4272 ± 0,1519 | 0,0433 |
| n=5 | 0,4094 ± 0,0432 | 0,4983 ± 0,0235 | 0,1799 |
| n=20 | 0,4279 ± 0,0370 | 0,5008 ± 0,0222 | 0,5711 |
| n=50 | 0,4306 ± 0,0368 | 0,5008 ± 0,0222 | 1,3403 |

Com cinco backups de planejamento, a AUC é aproximadamente 2,60 vezes a da linha de base. Passar de 20 para 50 melhora a AUC apenas cerca de 0,64%, enquanto o tempo médio aumenta de 0,571 para 1,340 segundos. Os retornos finais médios de n=20 e n=50 coincidem nesta execução. Esses ganhos marginais não constituem evidência de superioridade estatística.

Nenhuma configuração atingiu o retorno ótimo em todas as sementes ao final. Mesmo com planejamento, algumas políticas mantiveram caminhos mais longos; alcançar a saída não significa necessariamente descobrir o trajeto mínimo.

A área sob a curva (AUC), normalizada pelo orçamento, resume a qualidade da política durante o aprendizado. Ela é calculada por trapézios sobre os checkpoints, incluindo a avaliação inicial; não é o retorno acumulado pelo comportamento ε-guloso. Uma política que aprende antes pode ter AUC maior mesmo quando o resultado final empata.

Os números devem ser interpretados junto às faixas. A evidência é deste labirinto e destes parâmetros; não autoriza uma regra universal de que mais planejamento seja sempre melhor. O mecanismo esperado é a reutilização de transições para propagar a recompensa terminal, não uma recompensa adicional inventada pelo agente.

### Custo e comparação justa

![Custo computacional no mesmo orçamento](media/custo.png)

Cada interação executa exatamente um backup real e `n` backups de planejamento. Portanto, as quatro configurações usam 6.000, 36.000, 126.000 e 306.000 atualizações por execução. A figura também mostra tempo médio e desvio entre sementes, excluindo avaliações, porém incluindo seleção de ações, interação e manutenção do modelo.

Essa comparação controla experiência, não computação. Tempos dependem da máquina e da carga; o número de backups é exato. Uma avaliação sob orçamento fixo de processamento seria outro experimento. **Planejamento troca computação por experiência; a troca deve aparecer em ambos os eixos de custo.**

### Varredura de hiperparâmetros

![Varredura de alpha e planejamento](media/varredura.png)

Variamos α em 0,1; 0,3; 0,5 e mantemos os quatro valores de `n`. São 20 sementes por combinação, de 3026 a 3045, com 3.000 interações. O horizonte menor e as sementes diferentes impedem comparar diretamente sua AUC com a tabela principal. É um estudo de sensibilidade, não uma seleção de hiperparâmetros seguida de confirmação independente.

| α | Q-learning | Dyna-Q, n=5 | Dyna-Q, n=20 | Dyna-Q, n=50 |
|---|---:|---:|---:|---:|
| 0,1 | 0,0173 | 0,3300 | 0,3630 | 0,3668 |
| 0,3 | 0,0173 | 0,3324 | 0,3631 | 0,3690 |
| 0,5 | 0,0173 | 0,3348 | 0,3639 | 0,3671 |

A figura inclui os desvios; a tabela resume as médias. O efeito de n supera o de α nesta grade. Para n=0, os retornos avaliados coincidiram nos três valores de α, embora as tabelas Q sejam diferentes. Recompensas determinísticas esparsas e escolhas baseadas na ordenação de Q podem ocultar mudanças na magnitude dos valores. Isso é um resultado deste protocolo, não independência geral em relação a α. Não apareceu uma curva em U, nem seria correto fabricá-la para corresponder a uma expectativa.

## Limites e continuação

Guardar a última transição é suficiente neste ambiente determinístico. Em uma tarefa estocástica, isso não representa toda a distribuição: repetir a última amostra pode exagerar resultados ocasionais. Uma continuação é aprender distribuições ou modelos de amostragem apropriados, com avaliação dos erros de modelo [1, § 8.1].

Se uma parede mudar, o modelo permanece incorreto até novas observações o corrigirem. Aumentar o planejamento pode amplificar essa informação desatualizada. Dyna-Q+ acrescenta incentivo para revisitar ações pouco recentes; esta extensão não está implementada e não deve ser confundida com simplesmente aumentar ε [1, § 8.3].

Planejar também não descobre, sozinho, transições jamais observadas. Nosso modelo só contém pares visitados. Finalmente, tabelas não escalam para estados contínuos sem discretização ou aproximação, e a passagem a modelos aproximados introduz novas fontes de erro. Métodos de planejamento priorizado constituem outra continuação, mudando quais atualizações merecem a computação disponível [1, § 8.4].

## Referências, adaptações e divergências

[1] SUTTON, Richard S.; BARTO, Andrew G. *Reinforcement Learning: An Introduction*. 2. ed. MIT Press, 2018. §§ 6.5 (Q-learning), 8.1–8.2 (modelos e Dyna-Q), 8.3 (modelo incorreto e Dyna-Q+), 8.4 (planejamento priorizado). [Página oficial e livro](http://incompleteideas.net/book/the-book-2nd.html).

[2] LEITE, Glauber Rodrigues. *PPGI071 — Aprendizado por Reforço*. [Repositório da disciplina](https://github.com/glauberrleite/curso-aprendizado-por-reforco). READMEs das aulas 01–04, slides HTML, scripts das aulas 01–02 e avaliação. Versão consultada: commit `5c842c93182626d055cfe9719000f556765ff143`.

O algoritmo e o ambiente são adaptados didaticamente de [1], com implementação escrita para este material. O formato, os símbolos e a CLI seguem [2]; nenhum script da disciplina foi copiado. Acrescentamos sinal terminal explícito, orçamento fixo de interações, avaliação separada, dados brutos e varredura. Não se trata de reprodução numérica literal da figura do livro.

Há duas diferenças a registrar. A fonte abrevia a recompensa por `R`; explicitamos sua correspondência a $R_{t+1}$. A aula 03 associa Markov à estacionariedade, mas aqui distinguimos essas hipóteses. Além disso, a lista de temas menciona UCB como posterior à aula 02, embora ele já apareça no material consultado. A reserva do tema e o conteúdo efetivamente apresentado devem ser confirmados com o professor.

## Uso de IA e reprodução

ChatGPT/Codex foi utilizado para elaborar o texto inicial, implementar o código, executar experimentos, produzir figuras e verificar consistência. A autoria acadêmica exige revisão e compreensão pelo responsável pela entrega; não se afirma que o aluno realizou manualmente essas etapas. Resultados numéricos provêm das execuções incluídas, não de valores inventados.

Consulte [scripts/README.md](scripts/README.md) para instalação e comandos. Os CSVs e metadados estão em `resultados/`; `VALIDACAO.md` registra as verificações. Antes de entregar, revise o material e confirme a reserva do tema. Nenhum email, reserva ou pull request foi enviado.
