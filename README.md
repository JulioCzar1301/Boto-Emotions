# Detector de Emoções — versão modular compacta

Esta versão reorganiza o script original em uma estrutura mais enxuta, mantendo a separação por responsabilidade sem fragmentar demais o código. A ideia é facilitar manutenção, testes e evolução do projeto, especialmente nas partes de detecção de emoções, extração de evidências faciais, fusão entre ENet e MediaPipe e controle temporal das emoções.

## Estrutura dos módulos

- `main.py`: ponto de entrada da aplicação; abre webcam, inicializa componentes e executa o loop principal.
- `config.py`: concentra caminhos, constantes, limiares, emoções e cores usadas pelo sistema.
- `models.py`: carrega o modelo ENet-B0 e cria o FaceLandmarker do MediaPipe.
- `processor.py`: coordena o processamento de cada frame, ligando captura, modelos, fusão, estado temporal e visualização.
- `features.py`: extrai evidências emocionais a partir dos blendshapes e landmarks do MediaPipe.
- `fusion.py`: combina as previsões do ENet com as evidências do MediaPipe e aplica regras de correção.
- `state.py`: controla suavização, histórico de features, histerese e persistência da emoção final.
- `quality.py`: avalia pose da cabeça, distância do rosto, assimetria facial e penalidades de qualidade.
- `visualization.py`: desenha bounding box, emoção final, scores e painel de debug na tela.
- `utils.py`: reúne funções pequenas e reutilizáveis, como normalização, clamp e seleção do maior score.
