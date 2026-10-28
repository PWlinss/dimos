interface ButtonProps {
  onClick: () => void;
  isActive: boolean;
  children: React.ReactNode;
}

export default function Button({ onClick, isActive, children }: ButtonProps): React.ReactElement {
  return (
    <button
      onClick={onClick}
      className={`command-button ${isActive ? "is-active" : ""}`}
    >
      {children}
    </button>
  );
}
