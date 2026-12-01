import { Navigate, Route, Routes, Link } from "react-router-dom";
import { Logo } from "./components/ui";
import Sidebar from "./components/Sidebar";
import Overview from "./pages/Overview";
import RecipePage from "./pages/RecipePage";
import RestApi from "./pages/RestApi";

export default function App() {
  return (
    <>
      <header className="topbar">
        <Link to="/" className="brand">
          <Logo />
          <div>
            <div className="brand-name">Unstructured Cookbook</div>
            <div className="brand-sub">Any file · search-ready</div>
          </div>
        </Link>

        <div className="spacer" />
      </header>
      <div className="shell">
        <Sidebar />
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/recipes/:id" element={<RecipePage />} />
          <Route path="/rest-api" element={<RestApi />} />
          <Route path="/realtime" element={<Navigate to="/rest-api" replace />} />
          <Route path="*" element={<Overview />} />
        </Routes>
      </div>
    </>
  );
}
