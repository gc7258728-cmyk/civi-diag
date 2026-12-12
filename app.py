"""CIVI-DIAG · Atelier de diagnostic routier sur données fictives."""
import copy
import io
import json
import math
import os
import re
from zipfile import BadZipFile
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from scipy import stats
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image

Q = ["Biyem-Assi", "Melen", "Ngoa-Ekellé", "Essos", "Mvog-Ada", "Bastos"]
F = {"Bitumineuse": ["Nids-de-poule", "Fissurations", "Orniérage", "Désagrégation", "Drainage"],
     "Bétonnée": ["Fissuration des dalles", "Joints détériorés", "Désaffleurement", "Écaillage", "Drainage"],
     "Terre/grave": ["Nids-de-poule", "Tôles ondulées", "Orniérage", "Érosion", "Drainage"]}
# Mesure principale, unité, deux seuils de gravité positive (valeurs par défaut).
SPEC = dict(zip(["Nids-de-poule","Fissurations","Orniérage","Désagrégation","Drainage",
                 "Fissuration des dalles","Joints détériorés","Désaffleurement","Écaillage","Tôles ondulées","Érosion"],
                [("Surface des nids","m²",3,10),("Longueur des fissures","m",10,40),
                 ("Profondeur des ornières","mm",8,20),("Surface désagrégée","m²",12,45),
                 ("Obstruction","%",20,60),("Longueur des fissures des dalles","m",8,30),
                 ("Longueur des joints détériorés","m",5,20),("Différence de niveau","mm",4,10),
                 ("Surface écaillée","m²",5,18),("Amplitude des tôles","mm",10,25),("Surface érodée","m²",10,40)]))
EXTRA = {"Nids-de-poule":"Nombre de nids", "Fissuration des dalles":"Dalles affectées"}
STATES = ["Évalué","Non évalué","Manquant"]
CLASSES = ["Bon","Acceptable","Moyen","Mauvais","Très mauvais"]
DATES = ["2025-01-15","2025-06-15","2025-11-15"]
ORIG = ["Démonstration","Saisie manuelle"]
TYPES = ["Longitudinale","Transversale","Faïençage"]
PAGES = ["Tableau de bord","Collecte des données","Base de données","Calculs et indices",
         "Analyses statistiques","Suivi temporel","Rapports et exportations","Comprendre et tester"]


def empty(source):
    return dict(version=1, origine=source, tronçons=[], observations=[], campagnes=DATES.copy(),
                seuils={f:list(v[2:]) for f,v in SPEC.items()})


def weights(kind):
    return [25,25,20,20,10] if kind == "Terre/grave" else [30,25,20,15,10]


def grade(value, limits):
    return 0 if value == 0 else 1 + int(value > limits[0]) + int(value > limits[1])


def index(kind, grades):
    if any(g is None for g in grades):
        return None
    return round(sum(w*g for w,g in zip(weights(kind), grades))/3, 8)


def classify(score):
    return "IPD incomplet" if pd.isna(score) else CLASSES[min(int(score//20),4)]


def generate(seed=42, counts=(20,15,15), zones=None, dates=None, level=1., limits=None):
    rng = np.random.default_rng(seed)
    db = empty(ORIG[0])
    db["campagnes"] = dates or DATES.copy()
    if limits:
        db["seuils"] = copy.deepcopy(limits)
    zones = zones or Q
    kinds = rng.permutation(np.repeat(list(F), counts))
    for i,kind in enumerate(kinds):
        tid = f"TR-{i+1:03}"
        t = dict(id=tid, quartier=zones[i%len(zones)], voie=f"Voie fictive {i+1:02}",
                 longueur=int(rng.integers(100,501)), largeur=float(rng.choice([5.,6.,7.,8.])),
                 chaussée=str(kind), création=db["campagnes"][0])
        db["tronçons"].append(t)
        values = rng.uniform(0,1.4,5)*level
        for j,day in enumerate(db["campagnes"]):
            if j:
                values = np.clip(values+rng.choice([-.32,0,.32],5),0,2)
            measures = {}
            for f,factor in zip(F[kind],values):
                val = round(float(max(0,factor-.12)*db["seuils"][f][1]),2)
                if SPEC[f][1] == "m²":
                    val = min(val,t["longueur"]*t["largeur"])
                if f == "Drainage":
                    val = min(100.,val)
                m = {"statut":"Évalué","valeur":val}
                if f in EXTRA:
                    m["nombre"] = math.ceil(val/2)
                if f == "Fissurations" and val:
                    m["type"] = str(rng.choice(TYPES))
                measures[f] = m
            db["observations"].append(dict(id=f"{tid}-C{j+1}",tronçon=tid,campagne=day,date=day,
                                           commentaire="",mesures=measures))
    return db


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    return type(x) in (int,float) and math.isfinite(x)


def validate(db, source):
    require(db["version"] == 1 and db["origine"] == source,"Version ou espace de données incompatible.")
    dates = db["campagnes"]
    require(1 <= len(dates) <= 3 and dates == sorted(set(dates)), "Prévoir 1 à 3 dates distinctes et croissantes.")
    for d in dates:
        require(date.fromisoformat(d).isoformat()==d,"Date invalide.")
    for f in SPEC:
        a,b = db["seuils"][f]
        require(number(a) and number(b) and 0<a<b,"Seuils invalides pour "+f)
    roads = {}
    for t in db["tronçons"]:
        tid = t["id"]
        require(re.fullmatch(r"TR-\d{3}",tid) and tid not in roads,"Identifiant de tronçon invalide ou répété.")
        require(t["quartier"] in Q and t["chaussée"] in F and t["voie"].strip(),"Fiche de tronçon incomplète.")
        require(all(number(t[k]) and t[k]>0 for k in ("longueur","largeur")), "Dimensions strictement positives requises.")
        date.fromisoformat(t["création"])
        roads[tid]=t
    require(len(roads)<=50,"Maximum de 50 tronçons par espace.")
    seen, pairs = set(), set()
    for o in db["observations"]:
        pair = o["tronçon"], o["campagne"]
        require(pair not in pairs and pair[0] in roads and pair[1] in dates,"Observation répétée ou référence inconnue.")
        require(isinstance(o["id"],str) and o["id"].strip() and o["id"] not in seen,"Identifiant d’observation répété ou vide.")
        t = roads[pair[0]]
        require(o["date"]==pair[1] and o["date"]>=t["création"],"Date incompatible avec le tronçon ou la campagne.")
        require(isinstance(o["commentaire"],str),"Commentaire invalide.")
        pairs.add(pair)
        seen.add(o["id"])
        require(set(o["mesures"])==set(F[t["chaussée"]]),"Familles incompatibles avec le revêtement.")
        for f,m in o["mesures"].items():
            require(m["statut"] in STATES,"Statut inconnu.")
            v=m.get("valeur")
            if m["statut"]!="Évalué":
                require(v is None and m.get("nombre") is None,"Une mesure non renseignée doit être vide.")
                continue
            require(number(v) and v>=0,"Mesure invalide : "+f)
            if SPEC[f][1]=="m²":
                require(v<=t["longueur"]*t["largeur"],"Surface affectée supérieure à celle du tronçon.")
            if f=="Drainage":
                require(v<=100,"L’obstruction doit être comprise entre 0 et 100 %.")
            if f in EXTRA:
                n=m.get("nombre")
                require(type(n) is int and n>=0 and (n==0)==(v==0),"Nombre entier et mesure cohérente requis : "+f)
            if f=="Fissurations" and v:
                require(m.get("type") in TYPES,"Type de fissuration requis.")
    return db


def tables(db):
    roads=pd.DataFrame(db["tronçons"],columns=["id","quartier","voie","longueur","largeur","chaussée","création"])
    refs={t["id"]:t for t in db["tronçons"]}
    rows, details=[], []
    for o in db["observations"]:
        t=refs[o["tronçon"]]
        area=t["longueur"]*t["largeur"]
        r={**t, **{k:v for k,v in o.items() if k!="mesures"}, "Surface (m²)":area}
        grades, contributions, missing=[],{},[]
        for f,w in zip(F[t["chaussée"]],weights(t["chaussée"])):
            m=o["mesures"][f]
            v=m.get("valeur")
            g=grade(v,db["seuils"][f]) if m["statut"]=="Évalué" else None
            grades.append(g)
            if g is None:
                missing.append(f+" ("+m["statut"]+")")
            else:
                contributions[f]=round(w*g/3,3)
            name,unit,*_=SPEC[f]
            r[f"{name} ({unit})"]=v
            r[f+" · statut"]=m["statut"]
            r[f+" · gravité"]=g
            if f=="Drainage":
                r["État du drainage"]=["Libre","Peu obstrué","Partiellement obstrué","Très obstrué"][g] if g is not None else m["statut"]
            if f in EXTRA:
                r[EXTRA[f]]=m.get("nombre")
            if f=="Fissurations":
                r["Type de fissuration"]=m.get("type")
            if unit=="m²" or f in ("Fissurations","Fissuration des dalles"):
                suffix=" (%)" if unit=="m²" else " (m/100 m²)"
                r[name+suffix]=None if v is None else 100*v/area
            if f=="Nids-de-poule":
                n=m.get("nombre")
                r["Nids pour 100 m²"]=None if n is None else 100*n/area
            details.append(dict(tronçon=t["id"],campagne=o["campagne"],quartier=t["quartier"],chaussée=t["chaussée"],
                                famille=f,gravité=g,points=contributions.get(f),statut=m["statut"]))
        r["IPD"]=index(t["chaussée"],grades)
        r["Classe"]=classify(r["IPD"])
        r["À renseigner"]=", ".join(missing)
        r["Contribution principale"]=", ".join(f for f,p in contributions.items() if p==max(contributions.values()) and p>0)
        rows.append(r)
    data=pd.DataFrame(rows)
    if rows:
        data["IPD"]=pd.to_numeric(data["IPD"]).astype(float)
    return roads,data,pd.DataFrame(details)


def describe(s):
    s=s.dropna()
    modes=s.mode()
    return {"Effectif":len(s),"Moyenne":s.mean(),"Médiane":s.median(),"Mode":modes.iloc[0] if len(modes)==1 else np.nan,
            "Minimum":s.min(),"Maximum":s.max(),"Étendue":s.max()-s.min(),"Variance":s.var(),
            "Écart-type":s.std(),"Q1":s.quantile(.25),"Q3":s.quantile(.75),
            "Écart interquartile":s.quantile(.75)-s.quantile(.25),"CV (%)":100*s.std()/s.mean() if s.mean() else np.nan}


def frequencies(d, groups):
    a=d.dropna(subset=["gravité"]).copy()
    a["présente"]=a["gravité"]>0
    out=a.groupby(groups)["présente"].agg(["count","sum"]).rename(columns={"count":"Évaluées","sum":"Présentes"})
    out["Fréquence relative"]=out["Présentes"]/out["Évaluées"]
    out["Pourcentage"]=100*out["Fréquence relative"]
    return out


def csv_bytes(frame):
    return frame.to_csv(index=False,sep=";").encode("utf-8-sig")


def export_frames(db):
    roads, data, _=tables(db)
    obs=pd.DataFrame([{**o,"mesures":json.dumps(o["mesures"],ensure_ascii=False)} for o in db["observations"]],
                     columns=["id","tronçon","campagne","date","commentaire","mesures"])
    results=[]
    if len(data):
        for day,part in data.groupby("campagne"):
            for col in part.select_dtypes("number"):
                results.append({"campagne":day,"variable":col,**describe(part[col])})
    frames={"Tronçons":roads,"Observations":obs,"Indicateurs":data,"Statistiques":pd.DataFrame(results)}
    for frame in frames.values():
        frame["Origine"]=db["origine"]
        frame["Nature"]="Simulation"
    return frames


def excel(frames):
    buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine="openpyxl") as writer:
        for name,frame in frames.items():
            frame.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name]
            ws.freeze_panes="B2"
            ws.auto_filter.ref=ws.dimensions
            for cells in ws.columns:
                ws.column_dimensions[cells[0].column_letter].width=min(55,max(len(str(c.value or "")) for c in cells)+2)
                for c in cells:
                    if c.data_type=="f":
                        c.data_type="s"
    return buf.getvalue()


def pdf(db):
    from xml.sax.saxutils import escape
    buf=io.BytesIO()
    doc=SimpleDocTemplate(buf,title="CIVI-DIAG | Rapport fictif",leftMargin=45,rightMargin=45)
    styles=getSampleStyleSheet()
    story=[]
    def para(s,style="BodyText"):
        story.append(Paragraph(escape(str(s)),styles[style]))
    def grid(rows):
        table=Table(rows,repeatRows=1,hAlign="LEFT")
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#102A43")),
                                   ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTSIZE",(0,0),(-1,-1),9),
                                   ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#edf3f7")])]))
        story.extend([table,Spacer(1,10)])
    roads,data,_=tables(db)
    para("CIVI-DIAG","Title")
    para("Diagnostic pédagogique des chaussées","Heading1")
    para("Yaoundé · Cameroun | Étude universitaire ENSPY")
    para("Rapport de simulation · "+db["origine"])
    para("Campagnes : "+", ".join(db["campagnes"]))
    story.append(PageBreak())
    para("Population et méthode","Heading1")
    para("Les quartiers servent de repères géographiques pour des voies fictives. Les mesures sont simulées ou saisies à titre d’exercice. Le générateur fait évoluer les mesures par variations positives, nulles ou négatives.")
    para("Les notes de 0 à 3 découlent de seuils pédagogiques. L’IPD additionne cinq contributions pondérées et requiert cinq notes disponibles.")
    if len(roads):
        para("Caractéristiques des tronçons","Heading2")
        grid([["Quartier","Tronçons","Longueur totale (m)"]]+[[q,len(g),f"{g.longueur.sum():.1f}"] for q,g in roads.groupby("quartier")])
    if len(data):
        para("Résultats par campagne","Heading2")
        grid([["Campagne","Observations","IPD complets","Moyenne","Médiane"]]+
             [[day,len(g),g.IPD.count(),f"{g.IPD.mean():.1f}",f"{g.IPD.median():.1f}"] for day,g in data.groupby("campagne")])
        fig=Figure(figsize=(6,2.5),layout="constrained")
        ax=fig.subplots()
        data.groupby("campagne").IPD.mean().plot.bar(ax=ax,color="#2876B9",rot=0)
        ax.set(ylabel="IPD moyen (points)",xlabel="Campagne fictive",ylim=(0,100))
        img=io.BytesIO()
        fig.savefig(img,format="png",dpi=130)
        img.seek(0)
        story.append(Image(img,width=420,height=175))
        story.append(PageBreak())
        day=data.campagne.max()
        para("Classement des tronçons · "+day,"Heading1")
        g=data[data.campagne==day].sort_values("IPD",ascending=False)
        grid([["Tronçon","Quartier","Chaussée","IPD","État"]]+
             [[r.tronçon,r.quartier,r.chaussée,"—" if pd.isna(r.IPD) else f"{r.IPD:.2f}",r.Classe] for r in g.itertuples()])
    para("Interprétation et limites","Heading2")
    para("Un IPD élevé traduit des gravités pondérées plus fortes. Les familles et leurs poids varient selon le revêtement. Les observations incomplètes sont exclues des moyennes.")
    para("Conclusion","Heading2")
    para("Ce classement sert à discuter les priorités dans le réseau fictif. Toute décision sur une route réelle demanderait une inspection et une expertise adaptées.")
    def footer(c,d):
        c.setFont("Helvetica",9)
        c.drawString(45,30,"CIVI-DIAG   /   Données fictives")
        c.drawRightString(550,30,str(d.page))
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return buf.getvalue()


def commit(candidate):
    validate(candidate,candidate["origine"])
    st.session_state[candidate["origine"]]=candidate
    st.session_state["notice"]="Données enregistrées."
    st.rerun()


def editor(db, existing_only=False):
    roads=db["tronçons"]
    if not roads:
        st.info("Créez un premier tronçon dans la collecte.")
        return
    tid=st.selectbox("Tronçon", [t["id"] for t in roads])
    day=st.selectbox("Campagne de la fiche",db["campagnes"])
    t=next(t for t in roads if t["id"]==tid)
    original=next((o for o in db["observations"] if (o["tronçon"],o["campagne"])==(tid,day)),None)
    if existing_only and not original:
        st.info("Aucune observation pour ce couple tronçon-campagne.")
        return
    with st.form(f"fiche-{db['origine']}-{tid}-{day}"):
        st.write(t["voie"],"·",t["quartier"],"·",t["chaussée"])
        measures={}
        for f in F[t["chaussée"]]:
            old=original["mesures"][f] if original else {}
            st.markdown("**"+f+"**")
            a,b=st.columns(2)
            status=a.selectbox("Évaluation · "+f,STATES,index=STATES.index(old.get("statut","Non évalué")))
            value=b.number_input(f"{SPEC[f][0]} ({SPEC[f][1]})",min_value=0.,value=float(old.get("valeur") or 0))
            m={"statut":status,"valeur":value if status=="Évalué" else None}
            if f in EXTRA:
                n=st.number_input(EXTRA[f],min_value=0,value=int(old.get("nombre") or 0))
                if status=="Évalué":
                    m["nombre"]=n
            if f=="Fissurations":
                ft=st.selectbox("Type de fissuration",TYPES,index=TYPES.index(old.get("type",TYPES[0])))
                if status=="Évalué" and value:
                    m["type"]=ft
            measures[f]=m
        note=st.text_input("Commentaire",original["commentaire"] if original else "")
        if st.form_submit_button("Enregistrer l’observation"):
            candidate=copy.deepcopy(db)
            candidate["observations"]=[o for o in candidate["observations"] if o!=original]
            candidate["observations"].append(dict(id=original["id"] if original else f"{tid}-{day}",tronçon=tid,
                                                  campagne=day,date=day,commentaire=note,mesures=measures))
            commit(candidate)
    if original and st.checkbox("Confirmer la suppression de cette observation"):
        if st.button("Supprimer l’observation"):
            candidate=copy.deepcopy(db)
            candidate["observations"].remove(original)
            commit(candidate)


def collection(db):
    if db["origine"]==ORIG[0]:
        st.caption("La génération remplace la démonstration active. Pour la conserver, exportez son JSON.")
        with st.form("générateur"):
            seed=st.number_input("Graine aléatoire",0,999999,42)
            zones=st.multiselect("Quartiers concernés",Q,Q)
            counts=[c.number_input(k,0,50,n) for c,k,n in zip(st.columns(3),F,(20,15,15))]
            level=st.select_slider("Niveau général",["Faible","Modéré","Élevé"],value="Modéré")
            count=st.selectbox("Nombre de campagnes",[1,2,3],index=2)
            days=[c.date_input(f"Date C{i+1}",date.fromisoformat(d)).isoformat() for i,(c,d) in enumerate(zip(st.columns(3),DATES))]
            limits={}
            with st.expander("Seuils pédagogiques de gravité"):
                st.caption("Zéro = absente. Les deux limites supérieures incluses délimitent les niveaux faible et modéré. Au-delà, la gravité est élevée.")
                for f,(name,unit,a,b) in SPEC.items():
                    cols=st.columns(2)
                    limits[f]=[c.number_input(f"{name} ({unit}) · {label}",min_value=.01,value=float(v))
                               for c,label,v in zip(cols,["faible","modéré"],db["seuils"][f])]
            if st.form_submit_button("Générer les données fictives"):
                require(zones and 1<=sum(counts)<=50,"Sélectionnez des quartiers et entre 1 et 50 tronçons.")
                commit(generate(seed,counts,zones,days[:count],{"Faible":.65,"Modéré":1,"Élevé":1.35}[level],limits))
        if st.button("Charger l’exemple fictif"):
            commit(generate())
        if st.checkbox("Confirmer la remise à zéro") and st.button("Réinitialiser les données fictives"):
            commit(empty(ORIG[0]))
        st.info("Pour saisir vos observations fictives, choisissez « Saisie manuelle » dans la barre latérale.")
    else:
        with st.expander("Gérer les campagnes"):
            dates=st.text_input("Dates ISO, séparées par des virgules",", ".join(db["campagnes"]))
            if st.button("Enregistrer les campagnes"):
                candidate=copy.deepcopy(db)
                candidate["campagnes"]=[d.strip() for d in dates.split(",")]
                commit(candidate)
        with st.expander("Créer un tronçon",expanded=not db["tronçons"]):
            with st.form("nouveau"):
                tid=st.text_input("Identifiant",f"TR-{1+max([int(t['id'][3:]) for t in db['tronçons']]+[0]):03}")
                name=st.text_input("Nom fictif de voie")
                zone=st.selectbox("Quartier",Q)
                kind=st.selectbox("Chaussée",list(F))
                length=st.number_input("Longueur (m)",min_value=.01,value=250.)
                width=st.number_input("Largeur (m)",min_value=.01,value=7.)
                created=st.date_input("Création",date.fromisoformat(db["campagnes"][0]))
                if st.form_submit_button("Créer le tronçon"):
                    require(name.strip(),"Indiquez le nom fictif de la voie.")
                    candidate=copy.deepcopy(db)
                    candidate["tronçons"].append(dict(id=tid,quartier=zone,voie=name,longueur=length,largeur=width,chaussée=kind,création=created.isoformat()))
                    commit(candidate)
        editor(db)


def subset(data,fields):
    for field in fields:
        choices=sorted(data[field].dropna().unique())
        keep=st.multiselect("Filtrer · "+field,choices,placeholder="Toutes les valeurs")
        if keep:
            data=data[data[field].isin(keep)]
    return data


def dashboard(data,d):
    with st.expander("Filtres du tableau de bord"):
        data=subset(data,["quartier","chaussée","campagne","Classe"])
    if data.empty:
        st.info("Aucune observation dans la sélection.")
        return
    recent=data.sort_values("campagne").drop_duplicates("tronçon",keep="last")
    ds=d.merge(recent[["tronçon","campagne"]],on=["tronçon","campagne"])
    freqs=frequencies(ds,["famille"]).sort_values("Pourcentage",ascending=False)
    st.caption("Les états et fréquences utilisent la dernière observation retenue de chaque tronçon.")
    metrics={"Tronçons":len(recent),"Observations":len(data),"Campagnes":data.campagne.nunique(),"Quartiers":recent.quartier.nunique(),
             "IPD moyen":f"{recent.IPD.mean():.1f}" if recent.IPD.count() else "—","Mauvais ou très mauvais":int((recent.IPD>=60).sum())}
    for i,(label,value) in enumerate(metrics.items()):
        if i%3==0:
            cols=st.columns(3)
        cols[i%3].metric(label,value)
    if len(freqs):
        leaders=freqs.index[freqs.Pourcentage==freqs.Pourcentage.max()].tolist()
        st.write("Dégradation la plus fréquente parmi les familles évaluées · "+", ".join(leaders)+f" ({freqs.Pourcentage.max():.1f} %)")
    for col in ["chaussée","Classe"]:
        st.bar_chart(recent[col].value_counts().rename("Tronçons"),color="#2876B9")
    if len(freqs):
        st.bar_chart(freqs["Pourcentage"],color="#F28C28")
    for col in ["quartier","chaussée"]:
        st.bar_chart(recent.groupby(col).IPD.mean().rename("IPD moyen"),color="#2876B9")
    st.line_chart(data.groupby("campagne").IPD.mean().rename("IPD moyen"))


def statistics(data,d):
    day=st.selectbox("Campagne analysée",sorted(data.campagne.unique()),index=len(data.campagne.unique())-1)
    a=data[data.campagne==day]
    d=d[d.campagne==day]
    cols=["IPD"]+[c for c in a.select_dtypes("number") if c!="IPD" and "gravité" not in c and a[c].count()]
    section=st.selectbox("Analyse",["Description","Fréquences et comparaisons","Corrélations","Régression","Kruskal-Wallis"])
    if section=="Description":
        col=st.selectbox("Variable",cols)
        st.dataframe(pd.Series(describe(pd.to_numeric(a[col])),name=col))
        st.plotly_chart(px.histogram(a,x=col,color="chaussée"))
        st.caption("Variance et écart-type échantillonnaux (n − 1). Mode affiché uniquement s’il est unique.")
    elif section=="Fréquences et comparaisons":
        group=st.selectbox("Comparer par",["quartier","chaussée"])
        st.dataframe(a.groupby(group).IPD.agg(["count","mean","median","min","max"]).set_axis(["Effectif valide","Moyenne","Médiane","Minimum","Maximum"],axis=1))
        st.plotly_chart(px.box(a,x=group,y="IPD",color="chaussée",points="all"))
        st.dataframe(frequencies(d,[group,"famille"]))
        st.dataframe(pd.crosstab([d[group],d.famille],d.gravité))
        st.dataframe(pd.crosstab(a.quartier,a.chaussée))
        st.dataframe(a.groupby(group)[[c for c in a if c.startswith("Surface ") and c.endswith("(m²)")]].mean())
        st.caption("Les surfaces sont comparées famille par famille. Les petits groupes et la composition en revêtements limitent les comparaisons. Les familles et les poids de l’IPD dépendent du revêtement.")
    elif section=="Corrélations":
        names=st.multiselect("Variables quantitatives",cols,default=cols[:min(4,len(cols))])
        method=st.radio("Méthode",["Pearson","Spearman"]).lower()
        if len(names)<2:
            st.info("Sélectionnez au moins deux variables.")
            return
        x=a[names].apply(pd.to_numeric)
        matrix=x.corr(method=method,min_periods=3)
        valid=x.notna().astype(int)
        st.plotly_chart(px.imshow(matrix,zmin=-1,zmax=1,color_continuous_scale="RdBu_r",text_auto=".2f",title="Coefficients par paire"))
        st.dataframe(valid.T@valid)
        st.caption("Effectifs par paire ci-dessus. Proche de +1 ou −1 : association forte, croissante ou décroissante. Pearson décrit la linéarité, Spearman l’ordre des rangs. Une association ne démontre aucune causalité.")
    elif section=="Régression":
        x=st.selectbox("Variable explicative X",cols,index=min(1,len(cols)-1))
        ys=[c for c in cols if c!=x]
        if not ys:
            st.info("Deux variables distinctes sont nécessaires.")
            return
        y=st.selectbox("Variable expliquée Y",ys)
        b=a[[x,y]].dropna()
        if len(b)<3 or min(b.nunique())<2:
            st.info("Il faut trois couples valides et deux variables non constantes.")
            return
        reg=stats.linregress(b[x],b[y])
        fig=px.scatter(b,x=x,y=y)
        ends=np.array([b[x].min(),b[x].max()])
        fig.add_scatter(x=ends,y=reg.intercept+reg.slope*ends,mode="lines",name="Droite ajustée")
        st.plotly_chart(fig)
        st.write(f"n = {len(b)} · Y = {reg.slope:.4g} X + ({reg.intercept:.4g}) · R² = {reg.rvalue**2:.3f} · r = {reg.rvalue:.3f}")
        if st.checkbox("Interpréter p sous hypothèses d’indépendance, de linéarité et de résidus normaux à variance constante"):
            st.write(f"Test de pente nulle · p = {reg.pvalue:.4g}")
        st.caption("Ajustement descriptif sur données fictives. Une relation, notamment avec une composante de l’IPD, ne démontre aucune causalité.")
    else:
        group=st.selectbox("Groupes indépendants",["quartier","chaussée"])
        alpha=st.selectbox("Seuil de décision",[.01,.05,.10],index=1)
        groups=[g.IPD.dropna() for _,g in a.groupby(group)]
        st.write("H₀ : mêmes distributions d’IPD. H₁ : au moins une distribution diffère.")
        if len(groups)<2 or min(map(len,groups))<5 or a.IPD.nunique()<2:
            st.info("Test indisponible : au moins deux groupes de cinq IPD valides et une variabilité globale sont requis.")
        elif st.checkbox("Supposer les tronçons indépendants pour cet exercice"):
            h,p=stats.kruskal(*groups)
            st.write(f"H = {h:.3f} · p = {p:.4g} · "+("Rejet de H₀." if p<alpha else "H₀ non rejetée."))
            st.caption("Une interprétation en termes de médianes suppose des distributions de formes comparables. Conclusion limitée au jeu simulé.")


def temporal(db,data):
    days=db["campagnes"]
    group=st.selectbox("Évolution par",["tronçon","quartier","chaussée"])
    if group=="tronçon":
        tid=st.selectbox("Tronçon suivi",sorted(data.tronçon.unique()))
        data=data[data.tronçon==tid]
    wide=data.pivot_table(index="campagne",columns=group,values="IPD",aggfunc="mean").reindex(days)
    st.line_chart(wide)
    st.caption("IPD moyen des observations disponibles par groupe et campagne. Un effectif variable peut modifier la moyenne.")
    st.dataframe(wide)
    byroad=data.pivot(index="tronçon",columns="campagne",values="IPD").reindex(columns=days)
    st.write("Variation entre campagnes consécutives, par tronçon")
    st.dataframe(byroad.diff(axis=1).iloc[:,1:])
    st.caption("Δ positif : aggravation. Δ négatif : amélioration. Zéro : stabilité. Une paire incomplète reste vide.")


def calculations(db,data,d):
    oid=st.selectbox("Observation",data.id)
    r=data[data.id==oid].iloc[0]
    ds=d[(d.tronçon==r.tronçon)&(d.campagne==r.campagne)]
    st.metric("IPD pédagogique","—" if pd.isna(r.IPD) else f"{r.IPD:.2f}",delta=None)
    st.write(r.Classe,r["À renseigner"])
    st.dataframe(ds[["famille","statut","gravité","points"]],hide_index=True)
    st.write("Contribution principale · "+(r["Contribution principale"] or "Aucune"))
    st.dataframe(r.dropna().to_frame("Valeur").astype(str))
    st.subheader("Scénario de réparation")
    chosen=st.multiselect("Familles améliorées",F[r.chaussée],default=["Drainage"])
    step=st.slider("Baisse de gravité (niveaux)",1,3,1)
    if pd.notna(r.IPD):
        grades=[max(0,int(g)-(step if f in chosen else 0)) for f,g in zip(ds.famille,ds.gravité)]
        after=index(r.chaussée,grades)
        st.write(f"IPD initial {r.IPD:.2f} · simulé {after:.2f} · variation {after-r.IPD:+.2f} · gain théorique {r.IPD-after:.2f} points.")
    st.caption("Scénario temporaire sur les notes, sans estimation de coût ni de durée de vie.")


def restore_table(db, frame, table):
    candidate=copy.deepcopy(db)
    require("Origine" in frame and "Nature" in frame and frame.Origine.eq(db["origine"]).all()
            and frame.Nature.eq("Simulation").all(),"Origine ou nature incompatible.")
    records=frame.drop(columns=["Origine","Nature"]).fillna("").to_dict("records")
    if table=="observations":
        for o in records:
            o["mesures"]=json.loads(o["mesures"])
    candidate[table]=records
    return validate(candidate,db["origine"])


def reports(db):
    frames=export_frames(db)
    st.caption("Périmètre des exports : tout l’espace actif. Le classeur et les CSV statistiques détaillent chaque campagne.")
    for name in ["Tronçons","Observations","Statistiques"]:
        st.download_button("CSV · "+name,csv_bytes(frames[name]),f"CIVI-DIAG-{name}.csv","text/csv")
    st.download_button("Classeur Excel",excel(frames),"CIVI-DIAG.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("Rapport PDF",pdf(db),"CIVI-DIAG.pdf","application/pdf")
    raw=json.dumps(db,ensure_ascii=False,indent=2,allow_nan=False).encode()
    st.download_button("Sauvegarde JSON",raw,"CIVI-DIAG.json","application/json")
    st.subheader("Restaurer ou importer")
    st.caption("JSON restaure tout l’espace de même origine. Un CSV remplace la table choisie. Un classeur remplace les deux tables avec les campagnes et seuils de l’espace actif. Utilisez les en-têtes des exports.")
    upload=st.file_uploader("Fichier à importer",type=["json","xlsx","csv"])
    table=st.selectbox("Table du CSV",["tronçons","observations"])
    if upload and st.button("Valider et remplacer"):
        ext=upload.name.lower()
        if ext.endswith(".json"):
            candidate=json.loads(upload.getvalue())
        elif ext.endswith(".csv"):
            candidate=restore_table(db,pd.read_csv(upload,sep=";",keep_default_na=False),table)
        else:
            sheets=pd.read_excel(upload,sheet_name=["Tronçons","Observations"],keep_default_na=False)
            candidate=copy.deepcopy(db)
            candidate["observations"]=[]
            candidate=restore_table(candidate,sheets["Tronçons"],"tronçons")
            candidate=restore_table(candidate,sheets["Observations"],"observations")
        validate(candidate,db["origine"])
        commit(candidate)
    folder=os.environ.get("CIVIDIAG_DATA_DIR")
    if folder:
        target=Path(folder).resolve()
        require(target!=Path(__file__).resolve().parent and Path(__file__).resolve().parent not in target.parents,"Choisissez un répertoire de sauvegarde extérieur au projet.")
        path=target/("demo.json" if db["origine"]==ORIG[0] else "manuel.json")
        if st.button("Enregistrer sur le disque local"):
            target.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target,delete=False) as f:
                f.write(raw)
            os.replace(f.name,path)
            st.success("Sauvegarde locale enregistrée.")
        if path.is_file() and st.button("Restaurer la sauvegarde locale"):
            commit(validate(json.loads(path.read_bytes()),db["origine"]))


def guide(db):
    st.write("Choisissez un espace dans la barre latérale. Générez un réseau ou créez une fiche manuelle, puis sélectionnez une observation dans Calculs et indices. En fin de séance, téléchargez le JSON.")
    st.markdown("""|Indicateur et utilité|Calcul avec unités|Lecture de l’exemple|
|---|---|---|
|Surface inspectée|S = longueur × largeur = 250 m × 7 m|1 750 m² de chaussée|
|Part surfacique d’un défaut|100 × surface du défaut / S = 100 × 35 / 1 750|2 % de la chaussée affectée|
|Densité de fissures|100 × longueur fissurée / S = 100 × 70 / 1 750|4 m de fissures pour 100 m²|
|Densité de nids|100 × nombre de nids / S = 100 × 7 / 1 750|0,4 nid pour 100 m²|
|Fréquence de présence|100 × présents / évalués = 100 × 6 / 10|60 % parmi les observations évaluées|
|Variation temporelle|IPD suivant − IPD précédent = 48 − 35|+13 points de dégradation|""")
    st.write("IPD = somme des poids en pourcentage × gravité / 3. Une note nulle indique une absence évaluée. Une mesure manquante ou non évaluée rend l’indice incomplet. Une famille étrangère au revêtement est non applicable.")
    kind=st.selectbox("Revêtement de l’exercice",list(F))
    grades=[st.slider(f"{f} · poids {w} %",0,3,g) for f,w,g in zip(F[kind],weights(kind),[3,2,2,1,3])]
    score=index(kind,grades)
    st.metric("IPD de l’exercice",f"{score:.2f}")
    st.write(classify(score),"· Cas de référence bitumineux (3, 2, 2, 1, 3) : 75 points, mauvais.")
    st.caption("Classes par limites inférieures incluses : 0 bon, 20 acceptable, 40 moyen, 60 mauvais, 80 très mauvais. L’indice est propre à cet exercice universitaire.")
    st.dataframe(pd.DataFrame([{"Famille":f,"Mesure":v[0],"Unité":v[1],"Maximum faible":db["seuils"][f][0],
                                "Maximum modéré":db["seuils"][f][1]} for f,v in SPEC.items()]))
    st.caption("Au-dessus de la seconde limite, la note vaut 3. Les seuils sont des conventions pédagogiques configurables dans le générateur.")


def main():
    st.set_page_config(page_title="CIVI-DIAG · Yaoundé",page_icon="🛣️",layout="wide")
    st.markdown("""<style>.banner{background:#102A43;color:white;border-left:6px solid #F28C28;padding:1rem 1.4rem;border-radius:6px;margin-bottom:1rem}
    .banner strong{font-size:1.6rem}.banner span{display:block;color:#DCE3EA}
    [data-testid="stMetric"]{border:1px solid #8399ad;border-top:4px solid #2876B9;padding:.7rem;border-radius:6px}
    </style><div class="banner"><strong>CIVI-DIAG</strong><span>Yaoundé · Diagnostic routier sur données fictives</span></div>""",unsafe_allow_html=True)
    for source in ORIG:
        if source not in st.session_state:
            st.session_state[source]=generate() if source==ORIG[0] else empty(source)
    source=st.sidebar.selectbox("Espace de travail",ORIG)
    icons=["▦","＋","▤","∑","▥","↗","⇩","◇"]
    page=st.sidebar.radio("Navigation",PAGES,format_func=lambda p:icons[PAGES.index(p)]+"  "+p)
    st.sidebar.caption("Données fictives · ENSPY\n\nThème clair ou sombre dans les paramètres de Streamlit.")
    db=st.session_state[source]
    roads,data,d=tables(db)
    st.header(page)
    st.caption(["État du réseau dans la sélection.","Préparez les campagnes et leurs observations.",
                "Recherchez une fiche ou corrigez une observation.","Examinez les mesures et testez une intervention.",
                "Explorez les distributions et associations par campagne.","Suivez les mêmes tronçons d’une campagne à l’autre.",
                "Téléchargez les résultats ou restaurez votre travail.","Vérifiez les calculs avec des exemples numériques."][PAGES.index(page)])
    if "notice" in st.session_state:
        st.success(st.session_state.pop("notice"))
    try:
        if page==PAGES[1]:
            collection(db)
        elif page==PAGES[2]:
            st.dataframe(roads,hide_index=True)
            if len(data):
                chosen=subset(data,["quartier","chaussée","campagne"])
                query=st.text_input("Rechercher un identifiant")
                st.dataframe(chosen[chosen.id.str.contains(query,regex=False,case=False)|chosen.tronçon.str.contains(query,regex=False,case=False)],hide_index=True)
            if source==ORIG[1]:
                editor(db,True)
        elif page==PAGES[6]:
            reports(db)
        elif page==PAGES[7]:
            guide(db)
        elif data.empty:
            st.info("Aucune observation. Ouvrez la collecte pour commencer.")
        elif page==PAGES[0]:
            dashboard(data,d)
        elif page==PAGES[3]:
            calculations(db,data,d)
        elif page==PAGES[4]:
            statistics(data,d)
        else:
            temporal(db,data)
    except (BadZipFile,ValueError,KeyError,TypeError,OSError,IndexError,AttributeError,OverflowError) as exc:
        st.error(f"Opération refusée. Vérifiez les données : {exc}")


if __name__=="__main__":
    main()



