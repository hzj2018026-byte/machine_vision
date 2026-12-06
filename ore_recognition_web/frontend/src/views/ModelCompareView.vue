<script setup>
import { onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import PageHeader from '../components/PageHeader.vue'
import api from '../api'

const router = useRouter()
const models = ref([])
const loading = ref(true)
const error = ref('')

function percent(value) {
  return value == null ? '待测' : `${(value * 100).toFixed(1)}%`
}

function useModel(item) {
  localStorage.setItem('selected_model', item.id)
  router.push({ path: '/shoot', query: { model: item.id } })
}

onMounted(async () => {
  try {
    models.value = await api.models()
  } catch (e) {
    error.value = e?.response?.data?.detail || '模型列表加载失败'
  } finally {
    loading.value = false
  }
})
</script>

<template>
  <PageHeader />

  <main class="page">
    <h1 class="page-title">模型对比</h1>
    <p class="page-subtitle">
      5 个模型，训练思路和定位不同。准确率统一用过滤测试集 397 张。
    </p>

    <p v-if="error" class="error-text">{{ error }}</p>
    <p v-if="loading" class="muted">加载模型中…</p>

    <div class="model-grid">
      <article v-for="item in models" :key="item.id" class="card model-card">
        <div class="model-card-head">
          <div>
            <h3>{{ item.name }}</h3>
            <span class="model-tag">{{ item.tag }}</span>
          </div>
          <strong class="model-big">{{ percent(item.accuracy) }}</strong>
        </div>
        <p>{{ item.desc }}</p>
        <div class="model-bar">
          <i :style="{ width: `${item.accuracy == null ? 0 : item.accuracy * 100}%` }" />
        </div>
        <button
          class="btn btn-ghost"
          :disabled="item.available === false"
          @click="useModel(item)"
        >
          {{ item.available === false ? '模型未就绪' : '用这个模型识别' }}
        </button>
      </article>
    </div>

    <p class="muted" style="font-size: 12px; margin-top: 18px">
      说明：集成模型为教师 + 学生 logits 平均；MobileNetV2 为移动端轻量模型。
    </p>
  </main>
</template>
