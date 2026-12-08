Trabalho em patologia digital. O objetivo é investigar, de maneira reprodutível, como as escolhas relativas a pré-processamento, representação, classificação, agregação e validação afetam a robustez do sistema.
 
- classificação
- clusterização (agrupamento)
 
Como ponto de partida, agrupar por cores e depois aplicar uma CNN.
 
### 2. Glossário inicial
 
|Termo|Descrição breve|
|---|---|
|**Baseline**|Implementação simples e reprodutível usada como ponto de comparação.|
|**Calibração**|Correspondência entre a confiança declarada pelo modelo e a frequência com que ele acerta.|
|**Domínio**|Contexto de aquisição dos dados, como laboratório, scanner ou protocolo de coloração.|
|**H&E**|Coloração por hematoxilina e eosina, comum em imagens histopatológicas.|
|**Lâmina digital / WSI**|Imagem digital de uma lâmina inteira (_Whole Slide Image_), potencialmente com gigapixels de tamanho.|
|**Mudança de domínio (domain shift)**|Alteração na distribuição das imagens entre o treinamento e o uso, causada por origem, coloração ou aquisição.|
|**Patch / tile**|Recorte menor extraído de uma imagem ou lâmina, processável individualmente.|
|**Divisão por paciente/lâmina**|Separação que impede que imagens do mesmo paciente ou da mesma lâmina apareçam tanto no treinamento quanto no teste.|
|**Validação externa**|Avaliação em dados coletados de uma fonte diferente da usada no treinamento.|
 
### 3. Objetivos de aprendizagem
 
- Aplicar operações de processamento de imagens a um problema real, justificando as escolhas feitas.
- Analisar cor, iluminação, textura, ruído, resolução, foco e artefatos de aquisição.
- Construir e comparar baselines de [classificação de imagens](https://www.dcc.ufrrj.br/moodle/mod/resource/view.php?id=17638 "Classificação de Imagens").
- Organizar experimentos com a devida separação entre desenvolvimento e avaliação.
- Medir qualidade preditiva, incerteza, custo computacional e robustez.
- Comunicar limitações, vieses e riscos de uma aplicação de visão computacional na área da saúde.
 
## 4. Ambiente
 
- **Python 3.13** é obrigatório. O TensorFlow não publica wheels para o 3.14+, portanto o
  projeto está fixado em `.python-version` e `requires-python`.
- Dependências: `requirements.txt` (ou `uv sync`, que lê o `pyproject.toml`).
 
```bash
uv sync --python 3.13          # cria o .venv e instala tudo
uv run pytest -q               # testes de fumaça (tiles sintéticos, não precisa do dataset)
```
 
## 5. Executando o pipeline
 
Todos os comandos leem os manifestos oficiais (`train.csv`, `validation.csv`,
`robustness.csv`, `labels.csv`) e a pasta de imagens distribuída pela
disciplina. A semente (seed) e a configuração ficam em `configs/baseline.yaml`.
 
```bash
# 1. verificar ambiente, versões e configuração
uv run pathoshift describe
 
# 2. validar os manifestos e gravar cópias normalizadas
uv run pathoshift prepare \
  --train data/train.csv --validation data/validation.csv \
  --robustness data/robustness.csv --labels data/labels.csv \
  --images-root data/images --output outputs/manifests
 
# 3. análise exploratória: classes, dimensões, cor, foco, fundo
uv run pathoshift inspect \
  --manifest data/validation.csv --images-root data/images --output outputs/eda
 
# 4. treinar o baseline clássico (descritores de cor/HSV + modelo linear)
uv run pathoshift train \
  --manifest data/train.csv --images-root data/images --output outputs/baseline.joblib
 
# 5. predizer a validação (grava o contrato de submissão)
uv run pathoshift predict \
  --manifest data/validation.csv --images-root data/images \
  --model outputs/baseline.joblib --output predictions_validation.csv
 
# 6. robustez: aplica as perturbações de robustness.csv e depois prediz
uv run pathoshift robustness \
  --manifest data/validation.csv --robustness data/robustness.csv \
  --images-root data/images --model outputs/baseline.joblib \
  --output predictions_robustness.csv
 
# 7. avaliador local: F1-macro, F1 por classe, matriz de confusão, galeria de erros
uv run pathoshift evaluate \
  --manifest data/validation.csv --predictions predictions_validation.csv \
  --robustness-predictions predictions_robustness.csv \
  --images-root data/images --output outputs/metrics.json
```
 
`predict`/`robustness` sempre gravam exatamente `image_id,predicted_label,confidence`
com `confidence` em `[0, 1]`, e se recusam a gravar quando os ids, os rótulos ou
o intervalo de confiança violam o contrato.
 
### Proposta: normalização de cor + remoção de ruído (denoising)
 
A motivação vem dos modos de falha do baseline descritos abaixo: o ruído gaussiano destrói
os descritores HSV, e o deslocamento de brilho/contraste move todos os bins dos histogramas.
O arquivo `src/pathoshift/preprocess.py` implementa uma etapa componível:
 
| Opção | Efeito | Alvo |
|---|---|---|
| `color: reinhard` | mapeia cada tile para as estatísticas CIELAB do conjunto de treino (ajustado somente em `train.csv`) | brilho/contraste, deriva de cor do scanner |
| `denoise: median\|gaussian` | suavização 3×3 antes da extração de características | ruído aditivo |
| `clahe: true` | equalização local de contraste em L | iluminação irregular |
 
Configurações: `configs/baseline.yaml` (nenhuma), `configs/proposal.yaml`
(Reinhard + mediana), `configs/ablation_no_denoise.yaml` (apenas Reinhard) e
`configs/ablation_no_normalization.yaml` (apenas mediana). A ablação é
reproduzida de ponta a ponta com:
 
```bash
uv run python scripts/run_ablation.py --clean
```
 
### CNN em TensorFlow
 
O comando `pathoshift cnn-train` treina uma MobileNetV3-Small (pesos ImageNet) com um
cronograma em duas etapas: backbone congelado e, depois, ajuste fino (fine-tuning) dos últimos blocos. O
F1-macro de validação guia a seleção do checkpoint. Pesos, estado de pré-processamento e
metadados são armazenados juntos, de modo que a inferência é autocontida e offline.
 
A CNN completa foi treinada em CPU (8 núcleos lógicos, sem GPU) e é a
configuração submetida. Seu artefato é `outputs/cnn_full/`; os arquivos `predictions_validation.csv`
e `predictions_robustness.csv` na raiz do repositório foram produzidos a partir dela.
 
```bash
# treinamento completo (a CPU levou ~1.724 s; GPU é opcional e não é necessária)
uv run pathoshift cnn-train --config configs/cnn.yaml \
  --manifest data/raw/train.csv --validation data/raw/validation.csv \
  --images-root data/images --output outputs/cnn_full --device cpu
 
# predição para os dois arquivos de submissão
uv run pathoshift cnn-predict --model outputs/cnn_full \
  --manifest data/raw/validation.csv --images-root data/images \
  --robustness data/raw/robustness.csv \
  --output predictions_validation.csv \
  --robustness-output predictions_robustness.csv --device cpu
 
# mesmo protocolo de avaliação do baseline
uv run pathoshift evaluate --manifest data/raw/validation.csv \
  --predictions predictions_validation.csv \
  --robustness-manifest data/raw/robustness.csv \
  --robustness-predictions predictions_robustness.csv \
  --images-root data/images --output outputs/metrics_submission.json
```
 
Recursos externos declarados: MobileNetV3-Small pré-treinada no ImageNet (aplicação
do Keras, baixada uma vez e armazenada localmente). Use `--weights none` para treinar
do zero caso a política final da disciplina proíba pesos pré-treinados.
 
### Pergunta de pesquisa
 
A normalização de coloração/cor antes do classificador reduz a queda de F1-macro
sob a perturbação de cor/brilho do `robustness.csv`?
 
### Resultados
 
Protocolo: treinar em `train.csv` (9,000), comparar em `validation.csv` (2,250),
avaliação final em `robustness.csv` (2,250 casos). Semente 42. As variantes clássicas
compartilham os mesmos descritores e o mesmo `logreg`; a CNN é treinada separadamente
em RGB bruto com pesos ImageNet. A configuração submetida é a CNN,
selecionada pelo F1-macro de validação antes de qualquer avaliação de robustez.
 
**Baseline**
 
| Split | Acurácia | F1-macro |
|---|---|---|
| validação | 0.8524 | 0.8528 |
| robustez | 0.5280 | 0.5340 |
 
Δ F1-macro = **−0.3187**
 
**Comparação controlada e ablação** (`scripts/run_ablation.py`)
 
| Variante | F1-macro val | F1-macro rob | Δ | acc val | acc rob | treino s | inferência s |
|---|---|---|---|---|---|---|---|
| baseline (sem pré-processamento) | 0.8528 | 0.5340 | −0.3187 | 0.8524 | 0.5280 | 231 | 65 |
| **proposta** (Reinhard + mediana) | 0.7994 | **0.6217** | **−0.1777** | 0.7991 | 0.6191 | 330 | 81 |
| ablação: apenas Reinhard | 0.7982 | 0.5663 | −0.2319 | 0.7982 | 0.5622 | 327 | 81 |
| ablação: apenas mediana | 0.8503 | 0.5838 | −0.2665 | 0.8498 | 0.5916 | 85 | 23 |
| **CNN** (MobileNetV3-Small, submetida) | **0.9643** | **0.9275** | **−0.0368** | **0.9640** | **0.9276** | 1,724 | 32 |
 
**F1-macro de robustez por perturbação**
 
| Variante | blur (desfoque) | cor (brilho/contraste) | jpeg | ruído |
|---|---|---|---|---|
| baseline | 0.4026 | 0.4468 | 0.7793 | 0.3000 |
| proposta | 0.7012 | 0.5096 | 0.6581 | 0.5863 |
| ablação: apenas Reinhard | 0.6462 | 0.5025 | 0.6344 | 0.4271 |
| ablação: apenas mediana | 0.5251 | 0.4136 | 0.7198 | 0.5870 |
| **CNN** | **0.9178** | **0.9113** | **0.9391** | **0.9416** |
 
Leitura dos resultados:
 
* A proposta eleva o F1-macro de robustez em **+0.088 absoluto (+16.4% relativo)**
  e reduz a queda validação→robustez de **−0.319 para −0.178**.
* O ganho **não é gratuito**: o F1-macro de validação cai 0.053 (0.8528 → 0.7994).
  O filtro de mediana remove detalhes de alta frequência que separam STR/DEB em
  tiles limpos.
* **A remoção de ruído (denoising) impulsiona os ganhos em ruído/blur** (ruído 0.300 → 0.586, blur 0.403 →
  0.701). A normalização sozinha mal altera o ruído (0.427).
* **O Reinhard é o que protege cor/brilho**: a mediana sozinha *prejudica* (0.4468 → 0.4136),
  enquanto Reinhard + mediana recupera para 0.5096 e o Reinhard
  sozinho alcança 0.5025.
* **O JPEG continua sendo o perdedor honesto**: 0.779 → 0.658. A filtragem por mediana remove
  exatamente o conteúdo de alta frequência que sobrevive à compressão; isso deve ser
  relatado como limitação, não escondido.
* As piores classes continuam sendo STR e DEB nos dois cenários (mais MUS na robustez),
  de modo que a proposta melhora a robustez de forma ampla em vez de remendar uma única classe.
* A **CNN domina ambos os splits** sem qualquer pré-processamento: validação
  0.9643, robustez 0.9275, queda de apenas −0.0368. Ela também vence em toda perturbação
  (0.911–0.942), portanto a fraqueza em JPEG é específica do pipeline clássico com
  filtro de mediana, e não da tarefa.
* A CNN usa RGB bruto; sua robustez não pode ser atribuída ao Reinhard ou à
  mediana. Testar essa combinação fica como trabalho futuro.
 
Custo: treinamento de 231 s (baseline) / 330 s (proposta) / 1,724 s (CNN); a inferência leva
65/81/32 s na validação e 45/86/29 s na robustez (baseline/proposta/CNN),
todos dentro do orçamento de 10 minutos por manifesto em CPU.
 
Semântica das perturbações: `color` é o caso oficial `brightness_contrast`
(`brightness=0.15;contrast=1.20`), aplicado como
`out = (x − 0.5)·contrast + 0.5 + brightness` no intervalo [0, 1]; a `seed`
de cada caso em `robustness.csv` é usada diretamente para o ruído gaussiano.
 
### Status
 
- [x] Ingestão de manifestos, validação e o contrato de submissão
- [x] Perturbações determinísticas (brilho/contraste, JPEG, blur, ruído)
- [x] Avaliador local (acurácia, F1-macro, F1 por classe, matriz de confusão, detalhamento por perturbação)
- [x] Baseline clássico (histogramas HSV + estatísticas de canal + modelo linear)
- [x] Proposta de normalização de cor/coloração (Reinhard + denoising por mediana)
- [x] Comparação controlada e ablação
- [x] CNN leve em TensorFlow (treinamento completo em CPU, 1,724 s)
- [x] Predições finais de submissão a partir da CNN (`outputs/cnn_full/`)
- [x] Relatório (6 páginas, `relatorio/main.pdf`)
- [ ] Apresentação (8 de dez. de 2026)
 
