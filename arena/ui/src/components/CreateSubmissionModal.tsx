import React, { useState } from 'react';
import { Plus, X } from 'lucide-react';
import { api } from '../api/client';
import type {
  ArchitectureGraph,
  CreateSubmissionPayload,
  SubmissionDetail,
  TaskCategoryId,
} from '../types/arena';
import { DEFAULT_CATEGORIES } from '../utils/format';

interface CreateSubmissionModalProps {
  open: boolean;
  onClose: () => void;
  defaultCategory?: TaskCategoryId;
  parentSubmission?: SubmissionDetail | null;
  onCreated: (created: SubmissionDetail) => void;
}

const DEFAULT_GRAPH: ArchitectureGraph = {
  nodes: [
    {
      id: 'input',
      label: 'Task Input',
      type: 'input',
      description: 'Incoming DevFlow request payload',
      config: {},
    },
    {
      id: 'prompt',
      label: 'Structured Prompt Builder',
      type: 'prompt',
      description: 'Assembles system instructions and delimited context',
      config: { delimiter: 'XML_TAG' },
    },
    {
      id: 'llm',
      label: '9router LLM Call',
      type: 'llm',
      description: 'OpenAI-compatible chat completion via 9router',
      config: { temperature: 0.0 },
    },
    {
      id: 'validator',
      label: 'Output Validator',
      type: 'validator',
      description: 'Deterministic DevFlow contract verification',
      config: { strict: true },
    },
    {
      id: 'output',
      label: 'Validated Output',
      type: 'output',
      description: 'Final verified payload',
      config: {},
    },
  ],
  edges: [
    { id: 'e1', source: 'input', target: 'prompt' },
    { id: 'e2', source: 'prompt', target: 'llm' },
    { id: 'e3', source: 'llm', target: 'validator' },
    { id: 'e4', source: 'validator', target: 'output', label: 'valid' },
  ],
};

export const CreateSubmissionModal: React.FC<CreateSubmissionModalProps> = ({
  open,
  onClose,
  defaultCategory = 'ci_summary',
  parentSubmission,
  onCreated,
}) => {
  const [agentName, setAgentName] = useState(
    parentSubmission ? parentSubmission.agent_name : 'Terra Architect'
  );
  const [versionTag, setVersionTag] = useState(
    parentSubmission ? `${parentSubmission.version_tag}-next` : 'v2'
  );
  const [category, setCategory] = useState<TaskCategoryId>(
    (parentSubmission?.category as TaskCategoryId) || defaultCategory
  );
  const [model, setModel] = useState(
    parentSubmission?.model_config?.model || 'cx/gpt-6.1-terra'
  );
  const [provider, setProvider] = useState(parentSubmission?.model_config?.provider || '9router');
  const [reasoningEffort, setReasoningEffort] = useState(
    parentSubmission?.model_config?.reasoning_effort || 'medium'
  );
  const [temperature, setTemperature] = useState(
    String(parentSubmission?.model_config?.temperature ?? 0.0)
  );
  const [maxTokens, setMaxTokens] = useState(
    String(parentSubmission?.model_config?.max_tokens ?? 1024)
  );
  const [gitCommit, setGitCommit] = useState('');
  const [description, setDescription] = useState(parentSubmission?.description || '');
  const [changelog, setChangelog] = useState('');
  const [systemPrompt, setSystemPrompt] = useState(
    parentSubmission?.prompts?.system ||
      'You are DevFlow AI assistant. Follow the output contract strictly.'
  );
  const [userTemplate, setUserTemplate] = useState(
    parentSubmission?.prompts?.user_template || '{{input}}'
  );
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      const payload: CreateSubmissionPayload = {
        agent_name: agentName.trim(),
        version_tag: versionTag.trim(),
        category,
        parent_id: parentSubmission?.id ?? null,
        is_baseline: false,
        description: description.trim() || `${agentName} ${versionTag} candidate submission`,
        changelog: changelog.trim() || 'Registered via Arena UI',
        git_commit: gitCommit.trim() || null,
        model_config: {
          provider: provider.trim(),
          model: model.trim(),
          base_url: 'http://9router:20128/v1',
          reasoning_effort: reasoningEffort,
          temperature: Number(temperature) || 0,
          max_tokens: Number(maxTokens) || 1024,
        },
        prompts: {
          system: systemPrompt,
          user_template: userTemplate,
        },
        output_schema: parentSubmission?.output_schema ?? null,
        architecture_graph: parentSubmission?.architecture_graph ?? DEFAULT_GRAPH,
      };
      const created = await api.createSubmission(payload);
      onCreated(created);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create submission');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4 backdrop-blur-sm">
      <div className="flex max-h-[90vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Register Immutable Agent Version
            </h2>
            <p className="text-xs text-slate-500">
              {parentSubmission
                ? `Branching from parent ${parentSubmission.agent_name} ${parentSubmission.version_tag}`
                : 'Creates a new versioned submission (immutable once stored).'}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="overflow-y-auto p-5 space-y-4">
          {error && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
              {error}
            </div>
          )}

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Agent Name
              </label>
              <input
                required
                value={agentName}
                onChange={(e) => setAgentName(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Version Tag
              </label>
              <input
                required
                value={versionTag}
                onChange={(e) => setVersionTag(e.target.value)}
                placeholder="e.g. v2, v3-cot"
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Category
              </label>
              <select
                value={category}
                disabled={Boolean(parentSubmission)}
                onChange={(e) => setCategory(e.target.value as TaskCategoryId)}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs bg-white focus:border-indigo-500 focus:outline-none disabled:bg-slate-100"
              >
                {DEFAULT_CATEGORIES.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
            <div className="col-span-2 sm:col-span-2">
              <label className="block text-xs font-medium text-slate-700 mb-1">Model</label>
              <input
                required
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Provider</label>
              <input
                value={provider}
                onChange={(e) => setProvider(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Effort</label>
              <select
                value={reasoningEffort}
                onChange={(e) => setReasoningEffort(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-2 py-1.5 font-mono text-xs bg-white"
              >
                <option value="none">none</option>
                <option value="low">low</option>
                <option value="medium">medium</option>
                <option value="high">high</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Temp</label>
              <input
                type="number"
                step="0.05"
                min="0"
                max="2"
                value={temperature}
                onChange={(e) => setTemperature(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Changelog Summary
              </label>
              <input
                value={changelog}
                onChange={(e) => setChangelog(e.target.value)}
                placeholder="What changed vs parent?"
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">Max Tokens</label>
                <input
                  type="number"
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">Git Commit</label>
                <input
                  value={gitCommit}
                  onChange={(e) => setGitCommit(e.target.value)}
                  placeholder="abc1234"
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">Description</label>
            <input
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Short architectural description"
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">System Prompt</label>
            <textarea
              rows={3}
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-[11px]"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">User Template</label>
            <textarea
              rows={2}
              value={userTemplate}
              onChange={(e) => setUserTemplate(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-[11px]"
            />
          </div>

          <div className="flex items-center justify-end gap-2 border-t border-slate-200 pt-3">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" />
              {submitting ? 'Creating...' : 'Create Immutable Version'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
