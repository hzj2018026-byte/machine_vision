<script setup>
import { onMounted, ref } from 'vue'
import api from '../../api'
import AdminPager from '../../components/AdminPager.vue'

const ores = ref([])
const oreKey = ref('')
const items = ref([])
const total = ref(0)
const page = ref(1)
const pageSize = 10
const loading = ref(true)
const error = ref('')

async function load(target = 1) {
  loading.value = true
  error.value = ''
  try {
    const data = await api.admin.quizQuestions({
      ore_key: oreKey.value,
      page: target,
      page_size: pageSize
    })
    items.value = data.items
    total.value = data.total
    page.value = target
  } catch (e) {
    error.value = e?.response?.data?.detail || '题库加载失败'
  } finally {
    loading.value = false
  }
}

async function toggle(item) {
  try {
    const data = await api.admin.toggleQuizQuestion(item.id, !item.enabled)
    item.enabled = data.enabled
  } catch (e) {
    error.value = e?.response?.data?.detail || '修改失败'
  }
}

onMounted(async () => {
  try {
    ores.value = await api.ores()
  } catch {
    ores.value = []
  }
  load(1)
})
</script>

<template>
  <div class="admin-panel">
    <div class="admin-toolbar">
      <select v-model="oreKey" @change="load(1)">
        <option value="">全部类别</option>
        <option v-for="ore in ores" :key="ore.key" :value="ore.key">
          {{ ore.name }}
        </option>
      </select>
      <button class="btn btn-ghost" style="padding: 9px 18px" @click="load(1)">
        刷新
      </button>
      <span class="chip" style="margin-left: auto">共 {{ total }} 题</span>
    </div>

    <p v-if="error" class="error-text">{{ error }}</p>
    <p v-if="loading" class="muted">正在加载…</p>

    <div v-else class="admin-table-wrap">
      <table class="admin-table">
        <thead>
          <tr>
            <th>ID</th>
            <th>图片</th>
            <th>类别 / 答案</th>
            <th>选项</th>
            <th>难度</th>
            <th>状态</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="item in items" :key="item.id">
            <td>{{ item.id }}</td>
            <td><img :src="item.image_path" :alt="item.correct_label" /></td>
            <td><strong>{{ item.correct_label }}</strong></td>
            <td class="quiz-options-cell">{{ item.options.join(' / ') }}</td>
            <td>{{ item.difficulty }}</td>
            <td>
              <span class="chip" :class="{ disabled: !item.enabled }">
                {{ item.enabled ? '启用' : '停用' }}
              </span>
            </td>
            <td>
              <button class="btn btn-ghost" style="padding: 6px 12px" @click="toggle(item)">
                {{ item.enabled ? '停用' : '启用' }}
              </button>
            </td>
          </tr>
          <tr v-if="!items.length">
            <td colspan="7" class="muted">题库为空，请先运行 make_quiz_bank.py 导入题目。</td>
          </tr>
        </tbody>
      </table>
    </div>

    <AdminPager :page="page" :page-size="pageSize" :total="total" @change="load" />
  </div>
</template>

<style scoped>
.quiz-options-cell {
  max-width: 220px;
  white-space: normal;
  color: var(--ink-soft);
  font-size: 12px;
}
.chip.disabled {
  background: rgba(181, 83, 60, 0.1);
  color: var(--rust);
}
</style>
