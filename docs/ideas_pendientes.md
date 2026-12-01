# Ideas pendientes para el agente larper

Observaciones de juego que mejorarían mucho al agente, pero que no entraron en
la sesión del 30-nov por tiempo. Se incluirán cuando haya margen.

## 1. Estrategia por modos según el puesto

La dinámica de la carrera cambia con la posición. Un solo comportamiento no es
óptimo en todas.

- **Últimos puestos:** el juego da mejores items y algunas facilidades. Conviene
  ser agresivo: usarlos para remontar y buscar más cajas.
- **Puestos intermedios:** es la zona más difícil, en guerra constante con otros
  karts. Hay que esquivar, adelantar sin chocar y evitar ataques. Hoy es donde
  más pierde el agente: va por el centro y embiste a los bots.
- **2.º y 3.º:** guardar los items defensivos (escudo, chicle, banana) para
  cuando se llegue al 1.º.
- **1.º:** jugar a la defensiva. Priorizar items que protejan de ataques
  imposibles de evitar (tipo caparazón azul) y tirar objetos hacia atrás. En
  este caso específico, el reset puede servir para mantener velocidad y puesto.

Implementación sugerida:
- La red predice el puesto desde el número del HUD. La etiqueta `position` ya
  existe en el estado privilegiado.
- El teacher recibe reglas por modo y el controlador las aplica.
- Requiere etiquetas nuevas, recolección y reentrenamiento.

## 2. Eventos y efectos de los mapas

Algunos mapas (p. ej. fortmagma) tienen eventos que ayudan o quitan ventaja. El
teacher actual los ignora, así que el alumno no puede aprenderlos.

Hace falta:
- identificar los eventos de cada pista (qué son, cuándo y dónde ocurren);
- darle al teacher reglas para aprovecharlos o evitarlos;
- recolectar datos con ese comportamiento.

## 3. Uso correcto de cada item

Hoy el agente dispara cualquier item ~0,5 s después de obtenerlo.

- **Destapacaños (plunger):** dispararlo a una estructura u otro kart para
  engancharse y aprovechar su velocidad. Al azar se desperdicia.
- **Zipper:** usarlo en recta.
- **Escudos:** guardarlos si se está en o cerca del 1.º.
- Hace falta una cabeza que reconozca el tipo de item desde el ícono del HUD.
  La etiqueta `powerup` ya se guarda en los datos desde `wp_v2`.

## 4. Mirar y atacar hacia atrás

`look_back` permite ver a quien viene detrás y lanzar objetos hacia atrás para
evitar adelantamientos o defenderse. El alumno tendría que aprender cuándo mirar
atrás e interpretar esa vista.

## 5. Otras ideas evaluadas parcialmente

- **Evasión de karts:** implementada en el teacher (`avoid_karts`). Ganó ~0,8
  puestos (no significativo), pero fue 4 % más lenta. Podría servir solo en
  puestos intermedios (ver 1).
- **Atajos del grafo:** implementados (`take_shortcuts`). Ayudan en
  ravenbridge y sandtrack y empeoran en black_forest, candela y gran_paradiso.
  Activarlos solo por pista exige que el alumno los vea en los datos.
- **Golpear bots para quitarles velocidad:** no probado. En la física de STK el
  choque frena a ambos.

## 6. Aprender de los bots (iniciado el 30-nov)

- `scripts/bot_record.py` graba carreras de la IA Hard con cámara en tercera
  persona en varios bots. Etiqueta la **trayectoria real** de los que terminan
  en el top‑3 (no la línea central).
- **Pendiente:** carreras mixtas (nuestro agente + bots con cámara) para grabar
  a los bots que **más daño le hacen a nuestro agente**: quién lo golpea, con
  qué item y en qué tramo. Sirve para aprender a defenderse y a esquivarlos.
- **Pendiente:** analizar las estrategias de los ganadores: cuándo usan cada
  item, dónde derrapan y qué atajos toman.

## 7. Drift con mini‑turbo

Hoy el controlador decide el drift cuadro a cuadro según el ángulo de la curva
(umbral fijo). En SuperTuxKart el drift rinde al **sostenerlo para cargar el
mini‑turbo y soltarlo en el momento justo** (impulso de velocidad). Derrapar más
con la lógica actual siempre fue más lento en Hard. Implementar: mantener drift
durante toda la curva, medir la carga (chispas en el HUD/kart) y soltar al salir.

## 8. Self-play como aprendizaje

`scripts/league_self.py` ya corre ligas internas: 4 versiones nuestras + 16
bots en la misma carrera, con puesto y cara a cara. Siguiente paso: usar esas
carreras como **datos de entrenamiento**, por ejemplo con DAgger desde los
estados que generan nuestros propios agentes compitiendo entre sí, y rondas de
liga → entrenar → liga, para que las versiones mejoren compitiendo. El 30-nov
solo se usó para evaluar.
