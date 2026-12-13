"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Dashboard" },
  { href: "/chat", label: "Chat" },
  { href: "/explorer", label: "Explorer" },
  { href: "/evaluation", label: "Evaluation" },
];

export default function NavBar() {
  const pathname = usePathname();
  return (
    <header className="navbar">
      <div className="navbar-brand">
        <span className="brand-mark">◆</span>
        <span>RepoMind</span>
      </div>
      <nav className="navbar-links">
        {LINKS.map((link) => (
          <Link
            key={link.href}
            href={link.href}
            className={pathname === link.href ? "nav-link active" : "nav-link"}
          >
            {link.label}
          </Link>
        ))}
      </nav>
    </header>
  );
}
