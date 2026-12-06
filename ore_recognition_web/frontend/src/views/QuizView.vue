<script setup>
import { computed, onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import PageHeader from '../components/PageHeader.vue'
import api, { auth } from '../api'
import { formatPercent } from '../utils/format'

const route = useRoute()
const router = useRouter()

const MODES = [
  { id: 'random', label: '随机练习', icon: '🎲', desc: '10 道随机题，答完即解析' },
  { id: 'daily', label: '每日一题', icon: '📅', desc: '每天一道，养成观察习惯' },
  { id: 'category', label: '分类练习', icon: '🗂️', desc: '只练某一类，补短板' },
  { id: 'challenge', label: '挑战模式', icon: '⏱️', desc: '10 题一组，记录用时' },
  { id: 'wrong', label: '错题重练', icon: '🔁', desc: '只抽错题，答对即掌握' }
]

const mode = ref(String(route.query.mode || 'random'))
const oreKey = ref('')
const classes = ref([])
const questions = ref([])
const index = ref(0)
const sessionId = ref(null)
const selected = ref('')
const result = ref(null)
const hint = ref(null)
const usedHint = ref(false)
const hintLoading = ref(false)
const loading = ref(false)
const error = ref('')
const started = ref(false)
const finished = ref(false)
const answered = ref(0)
const correct = ref(0)
const accuracy = ref(0)
const startTime = ref(0)
const sessionStart = ref(0)
const elapsed = ref(0)
const hintModelId = ref(localStorage.getItem('selected_model') || 'resnet50_v2')
const hintModelName = ref('ResNet50 v2')

const loggedIn = computed(() => Boolean(auth.token))
const current = computed(() => questions.value[index.value] || null)
const progress = computed(() => {
  if (!questions.value.length) return 0
  return Math.round(((index.value + (result.value ? 1 : 0)) / questions.value.length) * 100)
})
const selectedMode = computed(
  () => MODES.find((item) => item.id === mode.value) || MODES[0]
)

onMounted(async () => {
  try {
    const cards = await api.ores()
    classes.value = cards.map((card) => card.key)
  } catch {
    classes.value = []
  }
  try {
    const models = await api.models()
    const active = models.find((item) => item.id === hintModelId.value)
    if (active) hintModelName.value = active.name
  } catch {
    // 使用默认模型名
  }
  if (route.query.mode === 'wrong' && loggedIn.value) {
    await start()
  } else if (route.query.start === '1') {
    await start()
  }
})

async function start() {
  if (mode.value === 'wrong' && !loggedIn.value) {
    router.push('/login')
    return
  }
  if (mode.value === 'category' && !oreKey.value) {
    error.value = '请先选择一个类别'
    return
  }
  loading.value = true
  error.value = ''
  result.value = null
  hint.value = null
  selected.value = ''
  finished.value = false
  try {
    const limit = mode.value === 'daily' ? 1 : 10
    const session = await api.quiz.startSession({
      mode: mode.value,
      total: limit
    })
    sessionId.value = session.id
    const data = await api.quiz.questions({
      mode: mode.value,
      ore_key: mode.value === 'category' ? oreKey.value : '',
      limit
    })
    questions.value = data
    index.value = 0
    answered.value = 0
    correct.value = 0
    accuracy.value = 0
    started.value = data.length > 0
    sessionStart.value = Date.now()
    startTime.value = Date.now()
    if (!data.length) {
      error.value = '这个模式暂时没有题目，换一个模式试试'
    }
  } catch (e) {
    error.value = e?.response?.data?.detail || '开始答题失败'
  } finally {
    loading.value = false
  }
}

function choose(label) {
  if (result.value) return
  selected.value = label
}

async function submit() {
  if (!current.value || !selected.value || result.value) return
  loading.value = true
  try {
    const payload = {
      question_id: current.value.id,
      selected_label: selected.value,
      time_spent_ms: Date.now() - startTime.value,
      session_id: sessionId.value,
      used_hint: usedHint.value,
      hint_model_id: usedHint.value ? hintModelId.value : null
    }
    result.value = await api.quiz.answer(payload)
    answered.value = result.value.answered
    correct.value = result.value.correct
    accuracy.value = result.value.accuracy
  } catch (e) {
    error.value = e?.response?.data?.detail || '提交失败，请重试'
  } finally {
    loading.value = false
  }
}

async function askHint() {
  if (!current.value || hintLoading.value || result.value) return
  hintLoading.value = true
  error.value = ''
  try {
    hint.value = await api.quiz.hint({
      question_id: current.value.id,
      model_id: hintModelId.value
    })
    hintModelName.value = hint.value.model_name
    usedHint.value = true
  } catch (e) {
    error.value = e?.response?.data?.detail || 'AI 求助失败'
  } finally {
    hintLoading.value = false
  }
}

function next() {
  if (!result.value) return
  if (index.value + 1 >= questions.value.length) {
    elapsed.value = Math.round((Date.now() - sessionStart.value) / 1000)
    finished.value = true
    started.value = false
    return
  }
  index.value += 1
  result.value = null
  hint.value = null
  usedHint.value = false
  selected.value = ''
  error.value = ''
  startTime.value = Date.now()
}

function restart() {
  started.value = false
  finished.value = false
  questions.value = []
  result.value = null
  selected.value = ''
  hint.value = null
  error.value = ''
}

function optionState(option) {
  if (!result.value) return ''
  if (option === result.value.correct_label) return 'correct'
  if (option === selected.value) return 'wrong'
  return ''
}

function backToModes() {
  restart()
}
</script>

<template>
  <PageHeader />

  <main class="page">
    <h1 class="page-title">识矿答题</h1>
    <p class="page-subtitle">
      看一眼矿石图片，选出它属于哪一类。答完马上告诉你辨别方法。
      <span v-if="!loggedIn">登录后可以保存错题和准确率。</span>
    </p>

    <p v-if="error" class="error-text">{{ error }}</p>

    <section v-if="!started && !finished" class="quiz-start card">
      <div class="panel-title">
        <h3>选择答题模式</h3>
        <span class="chip">共 {{ classes.length || 5 }} 类矿石</span>
      </div>

      <div class="quiz-mode-grid">
        <button
          v-for="item in MODES"
          :key="item.id"
          class="quiz-mode"
          :class="{ active: mode === item.id }"
          @click="mode = item.id"
        >
          <span class="quiz-mode-icon">{{ item.icon }}</span>
          <strong>{{ item.label }}</strong>
          <small>{{ item.desc }}</small>
        </button>
      </div>

      <div v-if="mode === 'category'" class="quiz-classes">
        <span class="muted">选择类别：</span>
        <button
          v-for="key in classes"
          :key="key"
          class="chip"
          :class="{ active: oreKey === key }"
          @click="oreKey = key"
        >
          {{ key }}
        </button>
      </div>

      <div class="quiz-start-actions">
        <button class="btn btn-primary" :disabled="loading" @click="start">
          {{ loading ? '准备中…' : '开始答题' }}
        </button>
        <span class="muted" style="font-size: 12px">
          AI 求助当前使用：{{ hintModelName }}
        </span>
      </div>
    </section>

    <section v-else-if="started && current" class="quiz-layout">
      <div class="card quiz-card">
        <div class="quiz-top">
          <span class="chip">{{ selectedMode.label }}</span>
          <span class="muted">{{ index + 1 }} / {{ questions.length }}</span>
        </div>
        <div class="quiz-progress">
          <i :style="{ width: `${Math.max(4, progress)}%` }" />
        </div>

        <div class="quiz-image-wrap">
          <img :src="current.image_url" :alt="`第 ${index + 1} 题`" />
        </div>

        <div class="quiz-options">
          <button
            v-for="option in current.options"
            :key="option"
            class="quiz-option"
            :class="[
              optionState(option),
              { selected: selected === option, disabled: Boolean(result) }
            ]"
            :disabled="Boolean(result)"
            @click="choose(option)"
          >
            {{ option }}
          </button>
        </div>

        <div v-if="!result" class="quiz-actions">
          <button class="btn btn-primary" :disabled="!selected || loading" @click="submit">
            {{ loading ? '判题中…' : '提交答案' }}
          </button>
          <button class="btn btn-ghost" :disabled="hintLoading || usedHint" @click="askHint">
            {{ hintLoading ? 'AI 思考中…' : usedHint ? '已使用求助' : `AI 求助 · ${hintModelName}` }}
          </button>
        </div>

        <div v-if="hint && !result" class="quiz-hint">
          <strong>AI 看了看，Top-3 是：</strong>
          <span v-for="item in hint.top3" :key="item.label" class="chip">
            {{ item.label }} {{ formatPercent(item.confidence) }}
          </span>
        </div>

        <div v-if="result" class="quiz-feedback" :class="{ ok: result.is_correct }">
          <div class="quiz-feedback-head">
            <strong>{{ result.is_correct ? '答对了！' : '再想想～' }}</strong>
            <span class="muted">正确答案：{{ result.correct_label }}</span>
          </div>
          <p class="quiz-explanation">{{ result.explanation }}</p>
          <div v-if="result.card" class="quiz-card-tips">
            <span class="chip">硬度 {{ result.card.hardness }}</span>
            <span class="chip">{{ result.card.luster }}</span>
            <span class="chip">条痕 {{ result.card.streak }}</span>
          </div>
          <div class="quiz-actions">
            <button class="btn btn-primary" @click="next">
              {{ index + 1 >= questions.length ? '查看本组成绩' : '下一题' }}
            </button>
            <router-link to="/gallery" class="btn btn-ghost">去看知识卡</router-link>
          </div>
        </div>
      </div>

      <aside class="card quiz-side">
        <h3>本组进度</h3>
        <div class="quiz-side-stats">
          <div><strong>{{ answered }}</strong><span>已答</span></div>
          <div><strong>{{ correct }}</strong><span>答对</span></div>
          <div><strong>{{ formatPercent(accuracy) }}</strong><span>正确率</span></div>
        </div>
        <p class="muted">
          提示：先用硬度、光泽、条痕判断，再选答案。
          不确定时可以点一次 AI 求助，但本组会被标记为“使用提示”。
        </p>
        <button class="btn btn-ghost" @click="backToModes">退出本组</button>
      </aside>
    </section>

    <section v-else-if="finished" class="quiz-summary card">
      <div class="quiz-summary-icon">🏆</div>
      <h2>本组完成</h2>
      <p class="muted">
        答了 {{ answered }} 题，答对 {{ correct }} 题，用时约 {{ elapsed }} 秒。
      </p>
      <div class="quiz-summary-score">{{ formatPercent(accuracy) }}</div>
      <p class="muted">正确率</p>
      <div class="quiz-actions" style="justify-content: center">
        <button class="btn btn-primary" @click="start">再来一组</button>
        <router-link v-if="loggedIn" to="/quiz/wrong" class="btn btn-ghost">
          查看错题本
        </router-link>
        <router-link v-if="loggedIn" to="/quiz/stats" class="btn btn-ghost">
          学习数据
        </router-link>
        <router-link v-else to="/login" class="btn btn-ghost">登录保存成绩</router-link>
      </div>
    </section>
  </main>
</template>
