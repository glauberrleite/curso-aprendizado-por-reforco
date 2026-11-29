# Verificação dos entregáveis

Data: 17/10/2026. Python testado: 3.12.14. Execução local em CPU.

## O que foi executado

- Experimento principal completo: 4 configurações × 20 sementes × 6.000 interações = 480.000 interações de treinamento; 80 treinamentos independentes (com sementes pareadas entre configurações).
- Varredura completa: 3 valores de α × 4 valores de n × 20 sementes × 3.000 interações = 720.000 interações; 240 treinamentos.
- Coleta principal: cerca de 45,3 segundos. Varredura: cerca de 71,7 segundos. Esses tempos são do laço de coleta, incluindo avaliações; a renderização das figuras acontece depois. Os tempos de treinamento nos CSVs excluem avaliações.
- Oito testes automatizados aprovados, incluindo uma conferência independente da atualização Q-learning, terminação e comparação com um caminho mínimo por BFS.
- Ambiente virtual novo, sem herança dos pacotes globais; dependências instaladas por pip e depois fixadas integralmente no `requirements.txt`.
- Oito testes aprovados também no ambiente novo.
- Experimento rápido completo repetido nesse ambiente: todas as linhas de métricas dos CSVs coincidiram com a primeira execução, excluindo apenas o campo de tempo.
- Inspeção visual das quatro figuras: rótulos, legendas e referências legíveis.
- Conferência de quantidade de sementes, orçamento, contagem exata de backups e limites dos retornos.

## Testes incluídos

1. Terminal elimina o termo de bootstrap mesmo com valores artificiais altos no sucessor.
2. Backup não terminal confere com cálculo manual.
3. Colisões, recompensa terminal e caminho mínimo de 14 passos.
4. Modelo contém apenas experiências observadas; contagem de backups e recorrência analítica conferem.
5. n=0 produz os mesmos valores de uma atualização de referência de Q-learning.
6. Avaliação não modifica Q.
7. Mesma semente reproduz treinamento; mudar frequência de avaliação não modifica Q.
8. Configuração demonstrativa encontra o ótimo calculado por BFS.

Execute `python scripts/testar.py` com o Python do ambiente virtual.

## Escopo da validação

Os experimentos sustentam conclusões sobre esta grade determinística, estas sementes e estes hiperparâmetros. Não demonstram superioridade universal nem significância estatística das pequenas diferenças entre 20 e 50 backups. Não houve teste em equipamento físico, avaliação de modelo estocástico ou implementação de Dyna-Q+.

Os comandos PowerShell foram fornecidos com caminhos compatíveis com Windows, mas a execução efetiva foi realizada em Linux. Tempos e renderização exata de fontes podem variar entre sistemas.

Não houve reserva de tema, envio por email ou publicação de pull request. Antes da entrega acadêmica, o aluno deve confirmar a disponibilidade do tema, conferir a autoria e dominar as decisões de implementação. A declaração de uso de IA está no README principal.
