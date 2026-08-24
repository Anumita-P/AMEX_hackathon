import { useEffect } from "react";
import type { ReactNode } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import { Nav } from "./components/shared";
import { getSession, homeFor, clearSession } from "./auth";
import Landing from "./pages/Landing";
import Login from "./pages/Login";
import AnalystDashboard from "./pages/AnalystDashboard";
import CaseWorkspace from "./pages/CaseWorkspace";
import DemoPage from "./pages/DemoPage";
import RulesReview from "./pages/RulesReview";
import MerchantPortal from "./pages/MerchantPortal";
import CardMemberPortal from "./pages/CardMemberPortal";
import FileDispute from "./pages/FileDispute";

type Role = "analyst" | "merchant" | "card_member";

function RequireAuth({ allow, children }: { allow: Role[]; children: ReactNode }) {
  const loc = useLocation();
  const session = getSession();
  if (!session) return <Navigate to="/login" state={{ from: loc.pathname }} replace />;
  if (!allow.includes(session.user.role)) return <Navigate to={homeFor(session.user.role)} replace />;
  return children;
}

export default function App() {
  // If any API call reports 401, drop the session and return to sign-in.
  useEffect(() => {
    const onUnauth = () => { clearSession(); window.location.assign("/login"); };
    window.addEventListener("auth:unauthorized", onUnauth);
    return () => window.removeEventListener("auth:unauthorized", onUnauth);
  }, []);

  return (
    <div>
      <Nav />
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/login" element={<Login />} />
        <Route path="/analyst" element={<RequireAuth allow={["analyst"]}><AnalystDashboard /></RequireAuth>} />
        <Route path="/analyst/case/:id" element={<RequireAuth allow={["analyst"]}><CaseWorkspace portal="analyst" /></RequireAuth>} />
        <Route path="/demo" element={<RequireAuth allow={["analyst"]}><DemoPage /></RequireAuth>} />
        <Route path="/analyst/rules" element={<RequireAuth allow={["analyst"]}><RulesReview /></RequireAuth>} />
        <Route path="/merchant" element={<RequireAuth allow={["merchant"]}><MerchantPortal /></RequireAuth>} />
        <Route path="/merchant/case/:id" element={<RequireAuth allow={["merchant"]}><CaseWorkspace portal="merchant" /></RequireAuth>} />
        <Route path="/cardmember" element={<RequireAuth allow={["card_member"]}><CardMemberPortal /></RequireAuth>} />
        <Route path="/cardmember/new" element={<RequireAuth allow={["card_member"]}><FileDispute /></RequireAuth>} />
        <Route path="/cardmember/case/:id" element={<RequireAuth allow={["card_member"]}><CaseWorkspace portal="cardmember" /></RequireAuth>} />
      </Routes>
    </div>
  );
}
