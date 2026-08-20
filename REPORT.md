# Планирование последовательностей интенций поверх Forward-Backward представлений

> **Статус документа:** рабочий научный отчёт. В него включены только уже установленные факты о постановке задачи, теории, предоставленном checkpoint и воспроизведении исходного FB π-Switch. Разделы с итоговым методом и сравнительными результатами будут добавлены после завершения экспериментов. Предварительные проверки не трактуются как итоговые оценки качества.

## Аннотация

В работе исследуется задача многошагового планирования поверх заранее обученных Forward-Backward (FB) представлений в offline zero-shot reinforcement learning. Исходной системой является FB π-Switch [2] — иерархический агент, который использует представления successor measure для выбора латентной промежуточной интенции и последующего управления через low-level политику. В тестовом задании требуется расширить этот механизм так, чтобы контроллер верхнего уровня рассуждал о последовательности интенций, не обучая отдельную генеративную модель мира и не используя дополнительное взаимодействие со средой для обучения планировщика [1].

На текущем этапе работы выполнен технический аудит исходного FB π-Switch по цепочке **теория → официальный код → предоставленный checkpoint → выполнение**. Установлены фактические архитектуры и размерности `F`, `B`, `low_actor` и `high_actor`, восстановлен способ построения представления задачи `z_r`, а также точная последовательность вычислений при выполнении агента. Отдельно зафиксировано принципиальное различие между истинной successor measure и её приближённой FB-факторизацией, а также между теоретической switching policy и фактическим управлением в коде. Воспроизведён локальный запуск предоставленного checkpoint и выполнена проверка эквивалентности нового пути выполнения исходному baseline. Полная статистическая оценка baseline и сравнение с многошаговым методом на нескольких seed остаются следующими этапами работы.

---

## 1. Постановка задачи

### 1.1. Offline zero-shot RL

Рассматривается reward-free управляемый марковский процесс

\[
\mathcal M=(\mathcal S,\mathcal A,P,\gamma),
\]

где \(\mathcal S\) — пространство состояний, \(\mathcal A\) — пространство действий, \(P\) — динамика среды, а \(\gamma\in(0,1)\) — коэффициент дисконтирования. На этапе предварительного обучения доступен offline-датасет переходов, но конкретная downstream-награда не фиксируется. После появления новой функции награды агент должен получить подходящее поведение без повторного обучения представлений и без сбора новых данных из среды.

В предоставленном тестовом задании основной средой является `antmaze-medium-navigate-v0` из OGBench [1,4]. Даны заранее обученные:

- Forward-представление \(F\);
- Backward-представление \(B\);
- low-level политика \(\pi^\ell(a\mid s,z)\);
- high-level контроллер FB π-Switch \(\pi^h\), служащий single-intention baseline.

Требуется разработать high-level механизм, способный учитывать **последовательность** промежуточных интенций, а не только одно текущее high-level решение. Основной критерий — улучшение относительно предоставленного baseline на `antmaze-medium-navigate-v0` при воспроизводимом сравнении на нескольких seed [1].

### 1.2. Ограничения исследования

Из постановки T-Lab следуют следующие ограничения [1]:

1. Не обучается генеративная модель мира или траекторий, генерирующая будущие состояния или полные последовательности состояний.
2. Для обучения планирующего механизма не собираются новые переходы из среды; разрешены только предоставленные offline-данные.
3. В основном варианте \(F\), \(B\) и low-level политика рассматриваются как готовая основа и не требуют переобучения.
4. Любое дообучение компонентов, если оно будет использовано, должно быть отдельно мотивировано и экспериментально отделено от эффекта самого планирования.
5. Итоговое сравнение должно включать предоставленный single-intention baseline и несколько seed.

В основной ветке исследования поэтому фиксируются \(F\), \(B\) и \(\pi^\ell\), а изменяемым объектом является только high-level механизм выбора исполняемой интенции.

---

## 2. Теоретическая основа

### 2.1. Successor measure

Для политики \(\pi\) successor measure (мера будущей посещаемости) описывает ожидаемую дисконтированную частоту будущих посещений. В исходной FB-работе Touati & Ollivier [3] она задаётся на state-action пространстве как

\[
M^\pi(s_0,a_0,X)
=
\sum_{t\ge 0}\gamma^t
\Pr\bigl((s_t,a_t)\in X\mid s_0,a_0,\pi\bigr),
\]

для измеримого множества \(X\subseteq\mathcal S\times\mathcal A\).

Для ограниченной функции награды \(r\) соответствующая \(Q\)-функция линейна по награде:

\[
Q_r^\pi(s_0,a_0)
=
\int r(s,a)\,M^\pi(s_0,a_0,ds,da).
\]

Это равенство относится к **истинной** successor measure. В дальнейшем важно не смешивать её с выходом нейросетевой FB-модели.

### 2.2. Forward-Backward факторизация

В идеальной FB-постановке [3] вводятся

\[
F:\mathcal S\times\mathcal A\times\mathcal Z\to\mathcal Z,
\qquad
B:\mathcal S\times\mathcal A\to\mathcal Z,
\]

и семейство политик \(\{\pi_z\}_{z\in\mathcal Z}\), для которых

\[
M^{\pi_z}(s_0,a_0,ds,da)
=
F(s_0,a_0,z)^\top B(s,a)\,\rho(ds,da),
\]

где \(\rho\) — распределение state-action пар в данных. Политика определяется как

\[
\pi_z(s)\in\arg\max_a F(s,a,z)^\top z.
\]

При точном выполнении условий FB-представления и для bounded reward

\[
z_r
=
\mathbb E_{(s,a)\sim\rho}[r(s,a)B(s,a)]
\]

индексирует оптимальную политику для этой награды [3, Theorem 2].

В нейросетевом низкоранговом случае factorization является приближённой. Поэтому далее для learned representation используется

\[
M^{\pi_z}\approx F^\top B\,\rho,
\]

а не точное равенство, если явно не рассматривается идеальный теоретический случай. Это различие принципиально для последующей композиции нескольких high-level шагов: ошибка приближения может накапливаться при последовательном использовании learned successor estimates.

### 2.3. State-level FB в FB π-Switch

FB π-Switch [2] использует action-free, или state-level, вариант представления. После маргинализации по действиям авторы рассматривают

\[
F:\mathcal S\times\mathcal Z\to\mathbb R^d,
\qquad
B:\mathcal S\to\mathbb R^d,
\]

с интерпретацией

\[
M_s^{\pi_z}(s')
\approx
F(s,z)^\top B(s').
\]

Тогда value для reward embedding \(z_r\) оценивается как

\[
V^{\pi_z}(s;r)
\approx
F(s,z)^\top z_r.
\]

Это уже практическая state-level конструкция FB π-Switch и не должна отождествляться с action-conditioned формулировкой исходной теоремы FB без дополнительных предположений.

---

## 3. Switching successor measures и исходный one-switch baseline

### 3.1. Switching policy

Пусть \(\pi_w\) — политика, связанная с промежуточной целью или интенцией \(w\), а \(\pi\) — политика продолжения. Рассматривается политика, которая сначала следует \(\pi_w\) до первого попадания в \(w\), после чего переключается на \(\pi\). Время первого достижения обозначим

\[
H_s^{\pi_w}(w).
\]

Для истинных successor measures Stojanovic & Proutiere [2, Theorem 1] доказывают точное тождество

\[
M_s^{\pi_w\to\pi}(s')
=
M_s^{\pi_w}(s')
+
\frac{M_s^{\pi_w}(w)}{M_w^{\pi_w}(w)}
\left(
M_w^\pi(s')-M_w^{\pi_w}(s')
\right).
\]

Это theorem-level результат: он относится к истинным successor measures и hitting-time switching policy.

### 3.2. Switching advantage

Для reward \(r\) соответствующий switching advantage равен [2, Corollary 1]

\[
A_s^{\pi_w\to\pi}(r)
=
V^{\pi_w}(s;r)
+
\frac{M_s^{\pi_w}(w)}{M_w^{\pi_w}(w)}
\left(
V^\pi(w;r)-V^{\pi_w}(w;r)
\right)
-
V^\pi(s;r).
\]

Эта величина измеряет преимущество переключения через \(w\) относительно непосредственного продолжения базовой политикой \(\pi\).

### 3.3. Переход к learned FB estimate

В FB π-Switch истинные successor quantities заменяются state-level FB-оценками. Введём удобное обозначение для двух forward-оценок checkpoint:

\[
\widehat V_e(s;z_g,z_i)
:=
F_e(s,\operatorname{Norm}(z_i))^\top z_g,
\qquad e\in\{1,2\}.
\]

Здесь \(z_i\) — conditioning intention, \(z_g\) — вектор, на который проектируется forward representation, а

\[
\operatorname{Norm}(z)
=
\sqrt d\,
\frac{z}{\lVert z\rVert_2+10^{-8}}.
\]

Для состояния-кандидата \(w\) используется \(z_w=B(w)\). В практических экспериментах статьи и в официальном коде high-level policy обучается не по полной FB-аппроксимации Corollary 1, а по упрощённой proxy-величине, поскольку один из локальных членов оказался трудным для устойчивой оценки [2, Appendix D.1]. Фактически код вычисляет для каждого ensemble member

\[
\widehat A_e(s,w,z)
=
\widehat V_e(s;z,z_w)
+
\frac{
\widehat V_e(s;z_w,z_w)
}{
\widehat V_e(w;z_w,z_w)
}
\widehat V_e(w;z,z)
-
\widehat V_e(s;z,z).
\]

Эта величина является **learned proxy score**, а не истинным switching advantage. В частности, denominator в истинной мере имеет структурные свойства occupancy measure, тогда как learned bilinear estimate не обязан сохранять положительность или нижнюю границу истинного \(M_w^{\pi_w}(w)\).

---

## 4. Что фактически делает baseline при выполнении

### 4.1. Важное различие между теорией и runtime

Теоретическая switching policy следует \(\pi_w\) до hitting time \(H_s^{\pi_w}(w)\), а затем переключается на policy continuation. Однако официальный FB π-Switch при тестировании выполняет другой вычислительный контур: **на каждом primitive environment step high-level policy вызывается заново** [2, Section 5; официальный код].

После однократного построения task embedding \(z_r\) один шаг управления имеет вид

\[
s_t,z_r
\xrightarrow{\pi^h}
\widetilde z_t
\xrightarrow{\operatorname{Norm}}
z_t
\xrightarrow{\pi^\ell}
a_t
\xrightarrow{P}
s_{t+1}.
\]

На следующем состоянии \(s_{t+1}\) high-level policy снова вычисляет новую интенцию.

Следовательно, термин **single-intention baseline** в этой работе не означает open-loop выполнение одной подцели в течение всего эпизода. Baseline уже выполняет реактивное перепланирование на каждом шаге. Его ограничение следует формулировать точнее: каждое high-level решение получено из one-switch training criterion и не является результатом явной совместной оценки последовательности будущих high-level решений.

### 4.2. Использование `F` во время выполнения

После обучения high-level policy forward representation \(F\) не участвует непосредственно в каждом environment step baseline. Она использовалась при формировании training signal для `high_actor`. На runtime используется

\[
B \quad \text{для построения } z_r,
\]

а затем

\[
\pi^h \rightarrow \pi^\ell
\]

на каждом шаге. Поэтому `high_actor` можно рассматривать как амортизированное приближение one-switch high-level решения: дорогое successor-based оценивание включено в его обучение, а не выполняется как явный поиск во время rollout.

### 4.3. Low-level policy и исходная FB-теорема

В исходной FB-теореме политика задаётся greedy-оператором по action-conditioned \(F(s,a,z)\). В предоставленном FB π-Switch checkpoint forward representation является state-level и не принимает действие как вход. Поэтому low-level policy в checkpoint не является буквальным вычислением

\[
\arg\max_a F(s,a,z)^\top z.
\]

Вместо этого используется отдельно обученная нейросетевая `low_actor`, условленная на \((s,z)\). Это практическая policy extraction, а не прямой theorem-level greedy operator исходной FB-формулировки.

---

## 5. Предоставленный checkpoint

### 5.1. Конфигурация

Из предоставленного `flags.json` установлены следующие параметры:

| Параметр | Значение |
|---|---:|
| environment | `ogbench-antmaze-medium-navigate-v0` |
| checkpoint seed | 0 |
| latent dimension \(d\) | 128 |
| discount \(\gamma\) | 0.99 |
| high-level AWR coefficient | 0.1 |
| latent normalization | включена |
| reward temperature | 0.0 |
| forward layer normalization | включена |
| backward layer normalization | включена |
| actor layer normalization | выключена |
| actor standard deviation | constant |
| hidden widths | 512, 512, 512 |

`flags.json` не содержит полного набора training hyperparameters текущего официального `main.py`, поэтому отсутствующие параметры не следует приписывать конкретному checkpoint без дополнительного источника.

### 5.2. Структура `params.pkl`

Прямой разбор предоставленного pickle-файла даёт

```text
agent
├── rng
└── network
    ├── step
    ├── params
    │   ├── modules_actor
    │   ├── modules_backward_repr
    │   ├── modules_forward_repr
    │   └── modules_high_actor
    └── opt_state
```

Значение `network.step` равно `500001`.

В checkpoint отсутствуют `modules_target_forward_repr` и `modules_target_backward_repr`, что согласуется с тем, что это конечный hierarchical-stage агент, а не checkpoint первого этапа representation training.

### 5.3. Размерности и число параметров

Для `antmaze-medium` observation dimension равна 29, action dimension — 8, latent dimension — 128. Поэтому совместный вход состояния и латента имеет размер

\[
29+128=157.
\]

Фактические parameter subtrees:

| Модуль | Фактическая архитектура по tensor shapes | Число параметров |
|---|---|---:|
| `modules_forward_repr` | ensemble из 2 MLP: \(157\to512\to512\to512\to128\) | 1,345,792 |
| `modules_backward_repr` | MLP: \(29\to512\to512\to512\to128\) | 607,360 |
| `modules_actor` | MLP mean: \(157\to512\to512\to512\to8\) | 610,312 |
| `modules_high_actor` | MLP mean: \(157\to512\to512\to512\to128\) | 671,872 |
| **Всего** |  | **3,235,336** |

Для `forward_repr` первый kernel имеет shape `[2, 157, 512]`, что непосредственно подтверждает double-value ensemble. Для `backward_repr` первый kernel имеет shape `[29, 512]`. Low-level actor заканчивается выходом размерности 8, high-level actor — размерности 128.

### 5.4. Frozen и trainable части

В hierarchical stage официального `fbpiswitch.py` optimizer mask разрешает изменение только `modules_high_actor`; `modules_forward_repr`, `modules_backward_repr` и `modules_actor` маскируются как frozen. Это соответствует основной постановке исследования: при дальнейшей разработке планировщика \(F\), \(B\) и low-level policy могут рассматриваться как фиксированная база.

---

## 6. Представление downstream-задачи \(z_r\)

### 6.1. Теория

В исходной FB-формулировке reward embedding имеет вид

\[
z_r
=
\mathbb E_\rho[r(s,a)B(s,a)].
\]

В state-only постановке используется аналогичная проекция reward на backward representation. В теоретическом выводе FB π-Switch появляется дополнительная density correction, однако авторы отдельно указывают, что в практических экспериментах используют более простой reward embedding без явного деления на \(\rho(s)\) [2].

### 6.2. Код checkpoint

Метод `infer_latent` получает набор observations и соответствующие downstream rewards. В коде

\[
w_i=\operatorname{softmax}(T r_i),
\]

после чего вычисляется reward-weighted average backward representations. Для предоставленного checkpoint

\[
T=0,
\]

поэтому веса softmax одинаковы. После вычисления вектор нормируется:

\[
z_r
\leftarrow
\sqrt{128}\frac{z_r}{\lVert z_r\rVert_2+10^{-8}}.
\]

При такой нормализации общий положительный scalar factor до нормализации не меняет направление итогового task embedding.

### 6.3. Goal-conditioned reward

Для maze navigation downstream reward определяется попаданием в окрестность цели. OGBench/FB π-Switch используют success radius 0.5 в \((x,y)\)-плоскости для AntMaze. При построении \(z_r\) validation dataset размечается бинарным reward относительно текущего goal, после чего по размеченным состояниям вычисляется task embedding.

Для произвольных целей важно контролировать число состояний dataset, попавших в reward neighborhood. Если таких состояний нет, empirical reward embedding не имеет нормальной поддержки в выбранной выборке; такие случаи должны логироваться отдельно, а не смешиваться с обычной оценкой качества агента.

---

## 7. Экспериментальная среда и критерий качества

### 7.1. OGBench AntMaze

OGBench [4] предназначен в том числе для проверки long-horizon reasoning и goal stitching. В AntMaze агент управляет 8-DoF quadruped; state observation содержит 29 компонент, действие — 8 непрерывных компонент в диапазоне \([-1,1]\). Для Medium, Large и Teleport максимальная длина эпизода составляет 1000 environment steps в протоколе FB π-Switch [2].

Основная задача данного исследования — `antmaze-medium-navigate-v0` [1]. Дополнительные Large, Giant и Teleport рассматриваются только как возможные bonus/stress-test среды после получения основного результата.

### 7.2. Официальная метрика

OGBench определяет пять заранее заданных state-goal pairs для каждой задачи и измеряет бинарный success. Основная агрегированная метрика — средняя доля успешных эпизодов по пяти evaluation goals [4].

Для данного проекта основной результат должен поэтому включать как минимум:

\[
\operatorname{SuccessRate}
=
\frac{N_{\mathrm{success}}}{N_{\mathrm{episodes}}},
\]

отдельно для пяти стандартных задач и их среднее. Для оценки статистической устойчивости необходимо использовать несколько seed, как прямо требует постановка T-Lab [1].

Дополнительные диагностические метрики (не заменяющие основной success rate):

- число environment steps до успеха;
- длина пройденного пути в \((x,y)\);
- финальное расстояние до goal при неуспехе;
- время вычисления;
- динамика high-level intention;
- позднее — вычислительная стоимость планировщика и чувствительность к числу candidate subgoals.

---

## 8. Восстановление runtime baseline

### 8.1. Цель восстановления

Перед разработкой нового high-level механизма необходимо отделить ошибки новой реализации от ошибок воспроизведения baseline. Поэтому первая инженерная задача проекта — получить независимый runtime-контур, который:

1. загружает предоставленный checkpoint;
2. строит \(z_r\) тем же способом, что официальный код;
3. вызывает `high_actor` и `low_actor` с теми же нормализациями;
4. выполняет `env.step` без изменения поведения агента;
5. сохраняет траекторию и диагностические величины.

### 8.2. Проверка эквивалентности

Для нового пути выполнения введён отдельный тест эквивалентности baseline. Его назначение — убедиться, что добавление логирования и будущего общего интерфейса контроллеров не изменяет сами действия исходного агента. При `temperature=0` новый путь должен численно воспроизводить исходный `sample_actions` на одинаковых входах.

Локальная проверка `tests/test_baseline_equivalence.py` проходит. Это является проверкой инженерной эквивалентности путей выполнения, но **не** является статистическим воспроизведением опубликованного success rate.

### 8.3. Предварительный sanity run

В качестве минимальной проверки полного контура был выполнен один эпизод на стандартной задаче 1 среды `ogbench-antmaze-medium-navigate-v0`:

| Величина | Значение |
|---|---:|
| Goal \((x,y)\) | \((20.0,20.0)\) |
| Число reward-positive состояний в выборке | 1897 / 100000 |
| Success | `True` |
| Число шагов | 983 |
| Длина пути | 135.468599 |
| Финальное расстояние до цели | 0.472935 |
| Время выполнения | 18.659 s |

Финальное расстояние меньше AntMaze success radius 0.5, что согласуется с `success=True`. Этот одиночный эпизод подтверждает работоспособность цепочки **checkpoint → task embedding → high-level policy → low-level policy → environment**, но не позволяет делать выводы о среднем качестве baseline или о его дисперсии.

---

## 9. Исследовательский вопрос

Главный вопрос работы формулируется следующим образом:

> Может ли явное использование последовательности латентных интенций улучшить long-horizon navigation поверх фиксированных FB-представлений и low-level policy по сравнению с предоставленным one-switch FB π-Switch high-level controller?

Важное уточнение следует из runtime-аудита: baseline уже перевыбирает интенцию каждый environment step. Поэтому проверяется не преимущество «нескольких подцелей вместо одной на весь эпизод», а преимущество **явного многошагового high-level lookahead** относительно последовательности локальных one-switch решений.

Рабочая гипотеза состоит в том, что learned low-rank FB estimates могут быть достаточно информативны локально, но менее точны на больших effective horizons. Такая мотивация согласуется с обсуждением Stojanovic & Proutiere [2], которые указывают на возможное ухудшение глобальной low-dimensional successor factorization и называют multi-subgoal planning естественным направлением продолжения FB π-Switch. При этом сами авторы отдельно отмечают риск накопления ошибок при chaining нескольких subgoals. Поэтому улучшение при увеличении глубины планирования **не предполагается заранее** и должно проверяться экспериментально.

На текущем этапе это именно эмпирическая гипотеза, а не доказанное свойство предоставленного checkpoint.

---

## 10. Контроль источников ошибки

При анализе будущего multi-intention метода необходимо разделять как минимум четыре класса ошибок.

### 10.1. Statistical error

Ограниченное число evaluation episodes и seed создаёт неопределённость оценки success rate. Итоговое сравнение не должно опираться на один rollout или один seed.

### 10.2. Approximation error

Истинная successor measure заменяется learned low-rank quantity \(F^\top B\). Даже если новая рекурсия математически корректна для точных successor measures, это не означает её точность после подстановки neural FB estimate.

### 10.3. Optimization error

Предоставленные \(F\), \(B\), low-level policy и high-level policy являются результатом конечного процесса оптимизации. Различие между theoretical optimum и обученными сетями необходимо сохранять в интерпретации.

### 10.4. Distribution shift

Планировщик может выбирать subgoals или latent intentions, плохо представленные в offline dataset или вне distribution, на которой обучались \(F\), \(B\) и \(\pi^\ell\). Поэтому качество explicit planner нельзя оценивать только по его внутреннему score; необходима проверка фактического исполнения low-level policy в среде.

---

## 11. Что пока не является результатом

На момент этой версии отчёта ещё **не установлены** следующие утверждения:

- что предоставленный baseline имеет конкретный средний success rate на локальной машине;
- что основной bottleneck baseline действительно находится в high-level planning, а не в low-level control;
- что multi-intention planning улучшает baseline;
- что увеличение глубины планирования монотонно улучшает качество;
- что какой-либо из рассматриваемых вариантов H0–H3 является глобально оптимальным;
- что learned FB-factorization достаточно точна для глубокой рекурсивной композиции.

Эти пункты должны быть разрешены экспериментами и не будут предполагаться в дальнейшем анализе.

---

## 12. Ближайший экспериментальный протокол

Следующий обязательный этап — получить воспроизводимую оценку исходного baseline до изменения high-level механизма:

1. прогнать все пять стандартных OGBench tasks;
2. повторить каждый task достаточное число раз с контролируемыми seed;
3. сохранить success, steps, path length и final distance;
4. сохранить траектории успешных и неуспешных эпизодов;
5. классифицировать основные виды failures;
6. только после этого сравнивать baseline с новым high-level механизмом на **одинаковых** start-goal scenarios и environment seeds.

Итоговый эксперимент должен различать улучшение от multi-step reasoning и возможное улучшение просто от большего объёма explicit candidate search. Для этого потребуются контрольные варианты с сопоставимым candidate set и вычислительным бюджетом.

---

## 13. Воспроизводимость

К финальной версии репозитория должны быть зафиксированы:

- точный checkpoint;
- версия OGBench;
- версия официального `switching-successor-measures` или commit hash;
- все параметры evaluation;
- список start-goal scenarios;
- environment seed и controller seed;
- способ построения \(z_r\);
- число reward-inference samples;
- код построения метрик и визуализаций;
- команды запуска baseline и нового метода.

Результаты каждого эпизода должны сохраняться независимо от итоговой агрегированной таблицы, чтобы численные выводы можно было перепроверить по исходным trajectories.

---

## 14. Ссылки

1. **T-Lab.** *Тестовое задание: планирование поверх FB-представлений*. Предоставленная постановка задания, 2026.
2. **Stojanovic, S., Proutiere, A.** *Switching Successor Measures for Hierarchical Zero-Shot Reinforcement Learning*. arXiv:2605.13207, 2026. https://arxiv.org/abs/2605.13207
3. **Touati, A., Ollivier, Y.** *Learning One Representation to Optimize All Rewards*. arXiv:2103.07945, 2021. https://arxiv.org/abs/2103.07945
4. **Park, S., Frans, K., Eysenbach, B., Levine, S.** *OGBench: Benchmarking Offline Goal-Conditioned RL*. ICLR 2025; arXiv:2410.20092. https://arxiv.org/abs/2410.20092
5. **Stojanovic & Proutiere.** Official `switching-successor-measures` repository. https://github.com/stestoKTH/switching-successor-measures
6. **Park et al.** Official OGBench repository. https://github.com/seohongpark/ogbench

---

## Приложение A. Терминологическая дисциплина отчёта

В дальнейшем используются следующие соглашения:

- \(M^\pi\) — истинная successor measure, определённая через математическое ожидание по траекториям среды;
- \(F^\top B\) — learned FB estimate; знак равенства с \(M^\pi\) используется только в явно обозначенном идеальном случае;
- `high_actor` — нейросетевой high-level controller checkpoint, а не операция точного максимума switching advantage;
- `low_actor` — обученная low-level policy checkpoint, а не буквальный greedy operator action-conditioned original FB;
- \(z_r\) — representation downstream reward/task;
- \(z_t\) — исполняемая low-level intention в момент \(t\);
- теорема, математический вывод, аппроксимация, эвристика и эмпирическая гипотеза маркируются отдельно и не подменяют друг друга.
