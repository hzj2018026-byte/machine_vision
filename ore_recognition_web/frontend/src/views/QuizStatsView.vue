<script setup>
import { computed, onMounted, ref } from 'vue'
import PageHeader from '../components/PageHeader.vue'
import api, { auth } from '../api'
import { formatPercent } from '../utils/format'

const loggedIn = computed(() => Boolean(auth.token))
const stats = ref(null)
const loading = ref(true)
const error = ref('')

const maxDay = computed(() => {
  const counts = (stats.value?.days || []).map((day) => day.count)
  return Math.max(1, ...counts)
})

function barHeight(count) {
  if (!count) return '6px'
  return `${Math.max(10, Math.round((count / maxDay.value) * 100))}%`
}

onMounted(async () => {
  if (!loggedIn.value) {
    loading.value = false
    return
  }
  try {
    stats.value = await api.quiz.stats()
  } catch (e) {
    error.value = e?.response?.data?.detail || '学习数据加载失败'
  } finally {
    loading.value = false
  }
})
</script>

<template>
  <PageHeader />

  <main class="page">
    <h1 class="page-title">学习数据</h1>
    <p class="page-subtitle">看看自己的正确率、薄弱类别和连续答题天数。</p>

    <div v-if="!loggedIn" class="card panel" style="text-align: center; padding: 50px 24px">
      <div style="font-size: 46px">📊</div>
      <h3 style="margin: 12px 0 6px">登录后查看学习数据</h3>
      <p class="muted" style="margin: 0 0 20px">答题记录、每类正确率和错题都需要登录后保存。</p>
      <router-link to="/login" class="btn btn-primary">去登录 / 注册</router-link>
    </div>

    <template v-else>
      <p v-if="error" class="error-text">{{ error }}</p>
      <p v-if="loading" class="muted">加载中…</p>

      <template v-if="stats">
        <div class="quiz-stats-grid">
          <div class="card stat-card">
            <div class="value">{{ stats.total }}</div>
            <div class="label">累计答题</div>
          </div>
          <div class="card stat-card">
            <div class="value">{{ formatPercent(stats.accuracy) }}</div>
            <div class="label">总正确率</div>
          </div>
          <div class="card stat-card">
            <div class="value">{{ stats.streak }}</div>
            <div class="label">连续答题天数</div>
          </div>
          <div class="card stat-card">
            <div class="value">{{ stats.wrong_count }}</div>
            <div class="label">待掌握错题</div>
          </div>
        </div>

        <section class="card panel">
          <div class="panel-title">
            <h3>各类掌握度</h3>
            <span class="chip">正确率</span>
          </div>
          <div class="class-bars">
            <div v-for="item in stats.per_class" :key="item.label" class="class-bar">
              <div class="class-bar-head">
                <strong>{{ item.label }}</strong>
                <span class="muted">{{ item.correct }} / {{ item.total }}</span>
                <b>{{ formatPercent(item.accuracy) }}</b>
              </div>
              <div class="class-bar-track">
                <i :style="{ width: item.accuracy > 0 ? `${Math.max(3, item.accuracy * 100)}%` : '0%' }" />
              </div>
            </div>
          </div>
        </section>

        <section class="card panel">
          <div class="panel-title">
            <h3>近 7 天答题</h3>
            <span class="chip">共 {{ stats.total }} 题</span>
          </div>
          <div class="week-chart">
            <div v-for="day in stats.days" :key="day.date" class="week-col">
              <span class="count">{{ day.count }}</span>
              <div class="track">
                <i :class="{ empty: !day.count }" :style="{ height: barHeight(day.count) }" />
              </div>
              <span class="day">{{ day.date }}</span>
            </div>
          </div>
        </section>

        <div class="quiz-start-actions" style="margin-top: 20px">
          <router-link to="/quiz" class="btn btn-primary">继续答题</router-link>
          <router-link to="/quiz/wrong" class="btn btn-ghost">去错题本</router-link>
        </div>
      </template>
    </template>
  </main>
</template>
