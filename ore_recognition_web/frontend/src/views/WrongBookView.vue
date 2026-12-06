<script setup>
import { computed, onMounted, ref } from 'vue'
import PageHeader from '../components/PageHeader.vue'
import api, { auth } from '../api'
import { formatTime } from '../utils/format'

const loggedIn = computed(() => Boolean(auth.token))
const items = ref([])
const loading = ref(true)
const error = ref('')

async function load() {
  if (!loggedIn.value) {
    loading.value = false
    return
  }
  try {
    items.value = await api.quiz.wrongBook(100)
  } catch (e) {
    error.value = e?.response?.data?.detail || '错题加载失败'
  } finally {
    loading.value = false
  }
}

onMounted(load)
</script>

<template>
  <PageHeader />

  <main class="page">
    <h1 class="page-title">错题本</h1>
    <p class="page-subtitle">
      答错的题会自动收进来。再答一次，答对后就会从错题本移除。
    </p>

    <div v-if="!loggedIn" class="card panel" style="text-align: center; padding: 50px 24px">
      <div style="font-size: 46px">📕</div>
      <h3 style="margin: 12px 0 6px">登录后才能保存错题</h3>
      <p class="muted" style="margin: 0 0 20px">登录后，答题记录、错题和准确率都会保存。</p>
      <router-link to="/login" class="btn btn-primary">去登录 / 注册</router-link>
    </div>

    <template v-else>
      <p v-if="error" class="error-text">{{ error }}</p>
      <div class="quiz-start-actions" style="margin-bottom: 20px">
        <router-link to="/quiz?mode=wrong" class="btn btn-primary">再练错题</router-link>
        <router-link to="/quiz" class="btn btn-ghost">随机练习</router-link>
        <span class="chip">{{ items.length }} 道待掌握</span>
      </div>

      <p v-if="loading" class="muted">加载错题中…</p>
      <div v-else-if="!items.length" class="card panel" style="text-align: center; padding: 40px">
        <div style="font-size: 40px">🎉</div>
        <h3 style="margin: 10px 0 6px">暂时没有错题</h3>
        <p class="muted" style="margin: 0">去答一组题，看看自己掌握得怎么样吧。</p>
      </div>

      <div v-else class="wrong-list">
        <article v-for="item in items" :key="item.question.id" class="card wrong-item">
          <img :src="item.question.image_url" :alt="item.correct_label" />
          <div class="wrong-body">
            <div class="wrong-head">
              <strong>{{ item.correct_label }}</strong>
              <span class="chip">错 {{ item.wrong_count }} 次</span>
            </div>
            <p class="muted">
              你选了「{{ item.selected_label }}」 · {{ formatTime(item.last_at) }}
            </p>
            <p class="wrong-explanation">{{ item.explanation }}</p>
          </div>
        </article>
      </div>
    </template>
  </main>
</template>
