A ideia aqui é trazer o básico necessário em tecnologias de simulação e aprendizado profundo (*Deep Learning*).
Especificamente, nesta disciplina, essa parte vai trazer conceitos que usam a lib Gymnasium e PyTorch.

# Sobre simulação

## Vantagens do treinamento no mundo real
- Nada representa o ambiente de forma mais completa do que o próprio ambiente real;
- Você não precisa gastar tempo criando e validando um modelo;
- É uma necessidade, para ambientes difíceis ou com mudanças constantes.

## Vantagens do treinamento com simulação
- Simulações rodam mais rápido que o mundo real e podem ser paralelas;
- Pode treinar com condições que seriam muito difíceis de aplicar em ambiente prático (falhas críticas ou teste interplanetário);
- Não existe risco de danificar o equipamento.

## Ambientes conhecidos para simulação (especialmente em robótica)

- Gazebo
- Mujoco
- CoppeliaSim
- MATLAB SimScape
- Genesis AI

## O conceito de *cheap simulation*

Para treinar um agente de RL, ele precisa interagir com o ambiente por milhares ou milhões de episódios (tentativa e erro). Se o seu ambiente de simulação for pesado, o treinamento pode demorar dias ou semanas.

- Fast Execution (desativar visualização e animação pode ser uma boa)
- Low Memory Usage
- Simplified Solvers

Dá para aplicar esses conceitos nos ambientes apresentados antes. Aqui vamos usar o [Gymnasium](https://gymnasium.farama.org/), um fork do lib *OpenAI Gym* que reimplementa a API, que já não é mais mantida.

# O Básico de Gymnasium

O [repositório do livro do Lapan](https://github.com/PacktPublishing/Deep-Reinforcement-Learning-Hands-On-Third-Edition) é mais interessante do que só replicar o código aqui

## Os *requirements* usados no livro
Usou Python 3.11

```
[text]
gymnasium[atari]==0.29.1
gymnasium[classic-control]==0.29.1
gymnasium[accept-rom-license]==0.29.1
moviepy==1.0.3
numpy<2
opencv-python==4.10.0.84
torch==2.5.0
torchvision==0.20.0
pytorch-ignite==0.5.1
tensorboard==2.18.0
mypy==1.8.0
ptan==0.8.1
stable-baselines3==2.3.2
torchrl==0.6.0
ray[tune]==2.37.0
pytest
```

# Sobre Deep Learning

A ideia não é trazer uma visão completa e profunda de Deep Learning, mas como podemos usar no contexto de RL, entrando no mundo de Deep Reinforcement Learning.

## Tensores

Um tensor, no contexto de Deep Learning (que não é necessariamente o mesmo da matemática *tensor algebra*, *tensor calculus*), é simplesmente um *array* multi-dimensional.
Eles generalizam escalares, vetores e matrizes para N dimensões, permitindo a representação eficiente de dados complexos como imagens (3D), vídeos (4D) e sequências temporais.
A principal vantagem dos tensores em redes neurais é a capacidade de execução em GPUs e TPUs, o que permite computação paralela massiva e acelerada, importante para as multiplicações de matrizes exigidas durante o treinamento e a inferência. Eles representam não apenas os dados de entrada, mas também os pesos, viéses e ativações intermediárias de cada camada da rede.

![tensores](media/tensores.png)

## Gradientes

Cálculo de gradientes de forma manual é difícil de implementar e debugar, mesmo em uma rede neural simples.
- Cálculo das derivadas de cada função
- Aplicação de regra da cadeia
- Atualização dos resultados

![gradiente](media/gradiente.png)

Usando PyTorch, todos os gradientes já são calculados, *backpropagados* e aplicados à rede. Você precisa definir apenas a topologia da rede usando primitiva da biblioteca.

## Funções de perda

Funções de perda (*Loss functions*) retornam um valor de perda (*loss value*). Elas são usadas para definir os objetivos de treinamento e retornar quão próxima a predição da rede está do resultado desejado.

🤔 Mas vimos que Reinforcement Learning não tem valor certo e errado.

É verdade: em RL não existe um "rótulo" dizendo qual era a ação correta. Mas isso não impede o uso de funções de perda, só muda **de onde vem o alvo**. Em vez de um rótulo fixo, o alvo é construído pelo próprio agente a partir da recompensa observada e da sua estimativa atual do futuro.

Por exemplo, no Deep Q-Learning, o alvo vem da equação de Bellman:

$$y = r + \gamma \max_{a'} Q(s', a')$$

e a perda é o erro quadrático entre a predição da rede e esse alvo:

$$\mathcal{L} = \big(Q(s, a) - y\big)^2$$

Ou seja, a rede é treinada como numa regressão (`MSELoss`), mas o "valor certo" é uma estimativa que vai melhorando junto com o agente (*bootstrapping*). Por isso o alvo muda a cada passo, o que torna o treinamento em RL menos estável do que no aprendizado supervisionado.

Funções de perda comuns são:
- MSELoss: O erro médio quadrático entre os argumentos. Muito comum em problemas de regressão.
- BCELoss e BCEWithLogits: Perda por entropia cruzada binária (*binary cross-entropy loss*). Geralmente usada em probelams de classificação binária.  
- CrossEntropyLoss e NLLLoss: Critérios famosos de "maximum likehood" que são usados em problemas de classificação multiclasse.

## Otimizadores

> The responsibility of the basic optimizer is to take the gradients of model parameters and change these parameters in order to decrease the loss value. By decreasing the loss value, we are pushing our model toward the desired output, which can give us hope for better model performance in the future.

- SGD: A vanilla stochastic gradient descent algorithm with an optional momentum extension
- RMSprop: An optimizer proposed by Geoffrey Hinton
- Adagrad: An adaptive gradients optimizer
- Adam: A quite successful and popular combination of both RMSprop and Adagrad