# Vehicle Detection

Este repositório é um protótipo  para detecção, rastreamento e identificação de cores de veículos em vídeos. Ele utiliza redes neurais profundas para detecção de objetos, algoritmos de rastreamento para manter a identidade dos veículos ao longo do tempo, e vários métodos para estimar a cor predominante de cada veículo.

![Vehicle Detection Demo](demo.gif)

## Características Principais

- Detecção de veículos usando Faster R-CNN
- Rastreamento de veículos entre frames com algoritmo SORT
- Identificação de cores através de múltiplos métodos:
  - Histograma de cores
  - Agrupamento K-Means
  - Média de cores
- Configuração flexível via Hydra
- Geração de relatórios em CSV

## Instalação

1. Clone o repositório:
```bash
git clone https://github.com/Paulo-Rozatto/vehicle-detection
cd vehicle-detection
```

2. Crie um ambiente virtual e instale as dependências:
```bash
python -m venv venv
source venv/bin/activate  # Linux/MacOS
venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

## Uso Básico

Execute o sistema com as configurações padrão:
```bash
python main.py
```

Para usar um vídeo específico:
```bash
python main.py video_path=./caminho/para/seu/video.mp4
```
> O dataset utilizado durante o desenvolvimento dessa aplicação está disponível em [https://www.kaggle.com/datasets/pkdarabi/vehicle-detection-image-dataset](https://www.kaggle.com/datasets/pkdarabi/vehicle-detection-image-dataset). Originalmente, criou-se um diretório `data/` para o qual os dados foram extraídos.

## Configuração

O sistema utiliza a biblioteca Hydra para auxiliar nas configurações. Os principais parâmetros podem ser ajustados no arquivo `configs/config.yaml`:

```yaml
# Detector
detection:
  _target_: detectors.fasterrcnn.FasterRCNNDetector
  backbone: mobilenet  # mobilenet ou resnet50
  weights: DEFAULT

# Tracker
tracking:
  _target_: trackers.sort_tracker.SortTracker
  max_age: 5          # Frames máximos sem detecção antes de remover o rastreamento
  min_hits: 2         # Detecções mínimas antes de iniciar o rastreamento
  iou_threshold: 0.3  # Limite de IOU para associação de detecções

# Definições de cores
colors:
  red:
    lower: [160, 0, 80]     # Limite mínimo em HSV
    upper: [179, 255, 255]  # Limite máximo em HSV

# Configurações gerais
video_path: ./data/vehicle/Sample_Video_HighQuality.mp4
target_width: 720      # Largura do frame de processamento
target_height: 480     # Altura do frame de processamento
color_estimator: histogram  # Método de estimativa de cor (histogram, kmeans, mean)
detection_threshold: 0.5    # Limite de confiança para detecções

# Configurações de saída
output:
  format: csv         # Formato do arquivo de saída (por equanto, apenas csv)
  path: outputs/${now:%Y-%m-%d-%H-%M-%S}/tracks.csv
```

### Métodos de Estimativa de Cor

Você pode escolher entre três métodos para estimar a cor do veículo:

1. **Histograma** (`color_estimator: histogram`):
   - Analisa o histograma de matizes na região do veículo
   
2. **K-Means** (`color_estimator: kmeans`):
   - Agrupa as cores na região do veículo usando K-Means e faz votação
   
3. **Média** (`color_estimator: mean`):
   - Calcula a cor média na região do veículo

## Personalização

### Adicionando Novas Cores

Para adicionar ou modificar as faixas de cores, edite a seção `colors` no arquivo de configuração:

```yaml
colors:
  new_color:
    lower: [H_min, S_min, V_min]  # Valores HSV mínimos
    upper: [H_max, S_max, V_max]  # Valores HSV máximos
```

### Usando Seu Próprio Vídeo

Passe o caminho para seu vídeo como parâmetro:
```bash
python main.py video_path=./meus_videos/trafego.mp4
```

### Modificando a Resolução de Processamento

Para melhor desempenho ou precisão, ajuste o tamanho do frame:
```bash
python main.py target_width=1280 target_height=720
```

## Saída

O sistema gera um arquivo CSV com os seguintes dados para cada veículo detectado:

- `video_id`: Identificador do vídeo analisado (configurado no arquivo YAML)
- `track_id`: ID único do veículo durante o rastreamento
- `frame_inicial`: Número do frame onde o veículo foi detectado pela primeira vez
- `frame_final`: Número do frame onde o veículo foi detectado pela última vez
- `cor`: Última cor predominante identificada
- `confianca_media`: Confiança média da estimativa de cor (valor entre 0 e 1)

Exemplo de saída:
```
video_id,track_id,frame_inicial,frame_final,cor,confianca_media
1,15,102,356,blue,0.87
1,22,105,342,red,0.92
1,8,110,355,white,0.78
...
```

## Desenvolvimento

### Estrutura do Projeto

```
vehicle-detection/
├── configs/              # Arquivos de configuração Hydra
│   └── colors/
│       └── default.yaml
│   └── detection/
│       └── fasterrcnn.yaml
│   └── tracking/
│       └── sort.yaml
│   └── config.yaml
├── detectors/            # Implementações de detectores
│   └── fasterrcnn.py
├── trackers/             # Implementações de trackers
│   └── sort_tracker.py
├── utils/                # Utilitários
│   └── track_logger.py
├── notebooks/            # Jupyter notebooks para experimentação
│   └── colors.ipynb
├── main.py               # Script principal
├── requirements.txt      # Dependências
└── README.md
```