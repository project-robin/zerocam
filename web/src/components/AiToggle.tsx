import React from 'react';

interface AiToggleProps {
  checked: boolean;
  available: boolean;
  disabled?: boolean;
  onChange: (next: boolean) => void;
  tone?: 'light' | 'dark';
}

/** Switch for model-assisted drawing reading. Off = geometry rules only, nothing leaves the machine. */
export const AiToggle: React.FC<AiToggleProps> = ({
  checked,
  available,
  disabled,
  onChange,
  tone = 'light',
}) => {
  const isOn = available && checked;
  const title = available
    ? 'On: drawings and the RFQ email are sent to the Drex model to read tolerances, threads and finishes. Off: geometry rules only, nothing leaves this machine.'
    : 'Set NACE_API_KEY on the server to read drawings with the Drex model.';

  return (
    <label className={`ai-toggle is-${tone} ${!available ? 'is-unavailable' : ''}`} title={title}>
      <input
        type="checkbox"
        role="switch"
        checked={isOn}
        disabled={disabled || !available}
        onChange={(e) => onChange(e.target.checked)}
        data-testid="ai-toggle"
      />
      <span className="ai-toggle-track" aria-hidden="true">
        <span className="ai-toggle-thumb" />
      </span>
      <span className="ai-toggle-text">
        Read drawings with AI
        <span className="ai-toggle-state">{available ? (isOn ? 'On' : 'Off') : 'Not set up'}</span>
      </span>
    </label>
  );
};
