' ============================================================================================
'  RAPPORT POWERPOINT "PRODUITS STRUCTURES"
'  Génère un PowerPoint à partir de la feuille Report active (Report, Report2...).
' ============================================================================================
'
'  UTILISATION
'    1. Une seule fois : renseigner CHEMIN_MODELE_PPT (chemin complet du modèle ttt.pptx).
'    2. Sur la feuille Report voulue, lancer la macro GenererRapportPPT.
'    3. Choisir le dossier de sortie : le rapport est créé (copie du modèle) et ouvert dans PowerPoint.
'
'  PRINCIPE
'    Le modèle PowerPoint donne le design : la macro REMPLIT ses formes, elle ne redessine rien.
'    Les formes sont retrouvées par leur nom (CarteChiffre1..6, TableauSynthese, TableauBarrieres,
'    PosLabel/PosFond/PosBarre/PosValeur 1..4, NotesSynthese, TableauRapport) : ne pas les renommer.
'    Les colonnes d'Excel sont repérées par leur titre (ligne 30), jamais par leur lettre.
'
'  DIAPOSITIVES REMPLIES
'    Synthèse 1/2    : cartes de chiffres, tableau du portefeuille, barrières, position des autocalls, notes
'    Synthèse 2/2    : graphiques d'Excel, collés à la place des images d'exemple
'    Portefeuille    : un tableau par page, colonnes choisies par les 1 / 0 de la ligne 28 (B à AN)
'    Remboursés      : feuille "Remb_" + nom du Report
'    Dates           : toutes les dates du modèle prennent la date de "Produit au jj/mm/aaaa" (Excel)
'    Le reste du modèle (profil, disclaimers, glossaire, texte du bas) n'est jamais modifié.
'
'  ORGANISATION DU CODE
'    Réglages (haut du module) : chemin, options, couleurs, seuils, mise en page
'    1) Point d'entrée         5) Graphiques (diapo 2/2)
'    2) Contrôles et lecture   6) Tableaux paginés (portefeuille, remboursés)
'       d'Excel                7) Outils
'    3) Dates
'    4) Synthèse (diapo 1/2)
'  Toutes les procédures commencent par Rpt_ pour ne pas gêner les autres modules.
' ============================================================================================

Option Explicit

'======================================================================
' REGLAGES
'======================================================================

' --- Fichiers ---
Private Const CHEMIN_MODELE_PPT As String = "\\serveur\partage\Modeles\ttt.pptx"   ' A MODIFIER UNE FOIS
Private Const NOM_FEUILLE_CONFIG_RPT As String = "Config_Import"

' --- Options de couleur du tableau "Portefeuille" (True = actif, False = désactivé) ---
Private Const COUPONS_EN_BLEU As Boolean = True      ' colonnes "Coupon Formule" et "Coupons Reçus" (aussi dans la synthèse)
Private Const CG_EN_VERT As Boolean = True           ' nom des produits capital garanti, description "(CG)..."

' --- Palette (format &HBBGGRR : l'équivalent RGB est donné en commentaire) ---
Private Const COULEUR_VERT_FONCE As Long = &H3C3C00& ' RGB(0, 60, 60)    chiffres du total, évolution positive
Private Const COULEUR_VERT As Long = &H85A155&       ' RGB(85, 161, 133) valeurs favorables, produits CG
Private Const COULEUR_ROUGE As Long = &HC0&          ' RGB(192, 0, 0)    valeurs défavorables, barre sous le seuil capital
Private Const COULEUR_BLEU As Long = &HA04E1F&       ' RGB(31, 78, 160)  coupons
Private Const COULEUR_NOIR As Long = &H0&            ' RGB(0, 0, 0)      texte par défaut
Private Const COULEUR_BLANC As Long = &HFFFFFF       ' RGB(255, 255, 255) fond des graphiques
Private Const COULEUR_TRAIT As Long = &HA6A6A6       ' RGB(166, 166, 166) traits verticaux si le modèle n'en a pas

' --- Seuils de couleur ---
Private Const SEUIL_VL_ROUGE As Double = 100         ' VL sous ce niveau (en %) : rouge, sinon vert

' --- Lecture de la feuille Report ---
Private Const LIGNE_ENTETE_RPT As Long = 30          ' titres des colonnes
Private Const PREMIERE_LIGNE_RPT As Long = 31        ' premier produit
Private Const NB_COLONNES_LUES As Long = 80          ' titres lus jusqu'à la colonne CB
Private Const LIGNE_CHOIX_COLONNES As Long = 28      ' 1 (affiché) / 0 (masqué) au-dessus des colonnes
Private Const COLONNE_DEBUT_CHOIX As Long = 2        ' B
Private Const COLONNE_FIN_CHOIX As Long = 40         ' AN

' --- Pagination ---
Private Const MAX_PRODUITS_PAGE As Long = 7          ' produits par diapo de détail (baisser si les pages sont trop chargées)
Private Const MAX_REMB_PAGE As Long = 10             ' lignes par diapo "remboursés"
Private Const LIMITE_BAS As Single = 456             ' un tableau ne descend jamais plus bas (texte du bas à 462 pt)

' --- Reconnaissance des diapos : nombre de colonnes (min à max) de leur tableau ---
Private Const COLS_SYNTHESE_MIN As Long = 6
Private Const COLS_SYNTHESE_MAX As Long = 9
Private Const COLS_REMB_MIN As Long = 11
Private Const COLS_REMB_MAX As Long = 13
Private Const COLS_DETAIL_MIN As Long = 14
Private Const COLS_DETAIL_MAX As Long = 20

' --- Graphiques (diapo synthèse 2/2) ---
Private Const MAX_GRAPHIQUES As Long = 6
Private Const ECART_GRAPHIQUES As Single = 10        ' espace entre deux graphiques
Private Const X_GAUCHE As Single = 46.2              ' marge gauche du modèle
Private Const LARGEUR_UTILE As Single = 864.6        ' largeur utile du modèle
Private Const Y_GRAPH As Single = 128                ' haut de la zone
Private Const H_GRAPH As Single = 330                ' hauteur de la zone (fin à 458 pt)
Private Const RATIO_BLOC_GRAPHIQUE As Single = 2     ' largeur / hauteur d'un graphique

'======================================================================
' VARIABLES DU MODULE (remplies pendant l'exécution, ne pas modifier)
'======================================================================

Private titresEntete(1 To 80) As String              ' titres de la ligne 30, en majuscules
Private colIsin As Long                              ' colonne "ISIN"
Private colNomC As Long                              ' colonne "NomProduit" (doublon du nom, jamais ajoutée)
Private colNomProduit As Long                        ' colonne du nom du produit (titre = date), toujours en premier
Private hauteurLigneModele As Single                 ' hauteur d'une ligne de données du modèle
Private produitsCG As Object                         ' ISIN des produits capital garanti

'======================================================================
' 1) POINT D'ENTREE
'======================================================================

Sub GenererRapportPPT()

    Dim ws As Worksheet
    Dim cheminModele As String, dossier As String, cheminSortie As String
    Dim dateClose As Date
    Dim lignesProduits As Collection, lignesRemb As Collection
    Dim entetesRemb As Variant
    Dim colsMasquees(1 To 60) As Boolean
    Dim colonnesTouchees As Boolean, etatSauve As Boolean
    Dim calcAvant As Long, evtAvant As Boolean
    Dim i As Long
    Dim pptApp As Object, pres As Object
    Dim sldSynth As Object, sldGraph As Object, sldDetail As Object, sldRemb As Object
    Dim pagesDetail As Collection, pagesRemb As Collection
    Dim entetesDetail As Variant
    Dim dateRapport As Date
    Dim k As Long
    Dim etape As String
    Dim resumeRapport As String
    Dim debut As Single

    If TypeName(ActiveSheet) <> "Worksheet" Then
        MsgBox "Active d'abord la feuille Report à utiliser.", vbExclamation
        Exit Sub
    End If
    Set ws = ActiveSheet

    If Not Rpt_FeuilleValide(ws) Then Exit Sub

    If VarType(ws.Cells(LIGNE_ENTETE_RPT, colNomProduit).Value) = vbDate Then
        dateClose = CDate(ws.Cells(LIGNE_ENTETE_RPT, colNomProduit).Value)
    Else
        dateClose = Date
    End If

    ' --- Chemins : modèle (fixe) puis dossier de sortie (seule question posée) ---
    cheminModele = Rpt_CheminModele()
    If cheminModele = "" Then Exit Sub

    dossier = Rpt_ChoisirDossier()
    If dossier = "" Then Exit Sub

    cheminSortie = dossier & "\Rapport_Produits_Structures_" & Rpt_NomPropre(ws.Name) & "_" & Format(dateClose, "yyyy-mm-dd") & ".pptx"
    If Dir(cheminSortie) <> "" Then
        cheminSortie = dossier & "\Rapport_Produits_Structures_" & Rpt_NomPropre(ws.Name) & "_" & Format(dateClose, "yyyy-mm-dd") & "_" & Format(Now, "hhnn") & ".pptx"
    End If

    debut = Timer
    dateRapport = dateClose                               ' toutes les dates du rapport = date de "Produit au"
    On Error GoTo Erreur

    ' --- Accélération : écran, calcul et événements suspendus ---
    calcAvant = Application.Calculation
    evtAvant = Application.EnableEvents
    etatSauve = True
    Application.ScreenUpdating = False
    Application.EnableEvents = False
    Application.Calculation = xlCalculationManual

    ' --- Colonnes masquées : affichées pendant la lecture, remises comme avant ensuite ---
    etape = "lecture de la feuille"
    For i = 1 To 60
        colsMasquees(i) = ws.Columns(i).Hidden
    Next i
    colonnesTouchees = True
    On Error Resume Next
    ws.Range("A:BH").EntireColumn.Hidden = False
    On Error GoTo Erreur

    Application.StatusBar = "Rapport PPT : lecture de la feuille " & ws.Name & "..."
    Set lignesProduits = Rpt_LireProduits(ws, dateClose, entetesDetail)
    If lignesProduits.Count = 0 Then
        MsgBox "Aucun produit trouvé à partir de la ligne " & PREMIERE_LIGNE_RPT & " (colonne B = ISIN).", vbExclamation
        GoTo Fin
    End If
    Set lignesRemb = Rpt_LireRembourses(ws, entetesRemb)

    ' --- Copie du modèle puis ouverture dans PowerPoint (fenêtre masquée, plus rapide) ---
    etape = "copie du modèle"
    Application.StatusBar = "Rapport PPT : copie du modèle..."
    On Error Resume Next
    FileCopy cheminModele, cheminSortie
    If Err.Number <> 0 Then
        MsgBox "Impossible de copier le modèle (ferme-le s'il est ouvert, vérifie le dossier de sortie) :" & vbCrLf & Err.Description, vbCritical
        On Error GoTo Erreur
        GoTo Fin
    End If
    On Error GoTo Erreur

    etape = "ouverture de PowerPoint"
    Set pptApp = CreateObject("PowerPoint.Application")
    Set pres = pptApp.Presentations.Open(cheminSortie, False, False, False)   ' ni lecture seule, ni sans titre, SANS fenêtre

    ' Diapos repérées par le nombre de colonnes de leur tableau
    Set sldSynth = Rpt_DiapoAvecTableau(pres, COLS_SYNTHESE_MIN, COLS_SYNTHESE_MAX)
    Set sldGraph = Rpt_DiapoAvecGraphiques(pres)
    Set sldDetail = Rpt_DiapoAvecTableau(pres, COLS_DETAIL_MIN, COLS_DETAIL_MAX)
    Set sldRemb = Rpt_DiapoAvecTableau(pres, COLS_REMB_MIN, COLS_REMB_MAX)
    If sldDetail Is Nothing Then
        MsgBox "Ce modèle n'est pas reconnu : la diapo ""Portefeuille"" (tableau de " & COLS_DETAIL_MIN & " à " & COLS_DETAIL_MAX & _
               " colonnes) est introuvable." & vbCrLf & cheminModele & vbCrLf & vbCrLf & _
               "Tableaux trouvés dans le modèle (diapo : nombre de colonnes) :" & vbCrLf & Rpt_ListeTableaux(pres), vbCritical
        pres.Saved = True
        pres.Close
        GoTo Fin
    End If

    ' Pages d'exemple supplémentaires du détail : retirées (les pages sont refaites)
    For k = pres.Slides.Count To 1 Step -1
        If pres.Slides(k).SlideIndex <> sldDetail.SlideIndex Then
            If Not Rpt_TableauNb(pres.Slides(k), COLS_DETAIL_MIN, COLS_DETAIL_MAX) Is Nothing Then pres.Slides(k).Delete
        End If
    Next k

    etape = "mise à jour des dates"
    Application.StatusBar = "Rapport PPT : dates..."
    Rpt_MettreAJourDates pres, dateRapport

    If Not sldSynth Is Nothing Then
        etape = "synthèse"
        Application.StatusBar = "Rapport PPT : synthèse..."
        Rpt_RemplirSynthese sldSynth, ws
    End If

    If Not sldGraph Is Nothing Then
        etape = "graphiques"
        Application.StatusBar = "Rapport PPT : graphiques..."
        Rpt_RemplirGraphiques sldGraph, ws
    End If

    etape = "détail des produits"
    Application.StatusBar = "Rapport PPT : détail des produits..."
    Set pagesDetail = Rpt_Paginer(sldDetail, entetesDetail, lignesProduits, MAX_PRODUITS_PAGE, "DETAIL", dateRapport)

    If Not sldRemb Is Nothing Then
        etape = "produits remboursés"
        Application.StatusBar = "Rapport PPT : produits remboursés..."
        If lignesRemb Is Nothing Then
            sldRemb.Delete                                  ' aucun remboursement : pas de diapo
        Else
            Set pagesRemb = Rpt_Paginer(sldRemb, entetesRemb, lignesRemb, MAX_REMB_PAGE, "REMB", dateRapport)
        End If
    End If

    etape = "enregistrement"
    pres.Save
    On Error Resume Next
    pptApp.Visible = True
    pres.NewWindow                                          ' la fenêtre n'est ouverte qu'à la fin
    pres.Windows(1).Activate
    On Error GoTo Erreur
    Application.StatusBar = False

    ' (pas de IIf : il évalue les deux côtés et plante sans remboursement)
    resumeRapport = lignesProduits.Count & " produit(s) sur " & pagesDetail.Count & " page(s)"
    If Not lignesRemb Is Nothing Then resumeRapport = resumeRapport & ", " & (lignesRemb.Count - 1) & " remboursement(s)"
    MsgBox "Rapport généré en " & Format(Timer - debut, "0") & " s et ouvert dans PowerPoint :" & vbCrLf & cheminSortie & vbCrLf & vbCrLf & resumeRapport, vbInformation

Fin:
    On Error Resume Next
    If colonnesTouchees Then
        For i = 1 To 60
            ws.Columns(i).Hidden = colsMasquees(i)
        Next i
    End If
    If etatSauve Then
        Application.Calculation = calcAvant
        Application.EnableEvents = evtAvant
    End If
    Application.StatusBar = False
    Application.ScreenUpdating = True
    ws.Activate
    Exit Sub

Erreur:
    MsgBox "Erreur pendant l'étape """ & etape & """ :" & vbCrLf & Err.Description, vbCritical
    On Error Resume Next
    If Not pres Is Nothing Then
        pres.Saved = True
        pres.Close
    End If
    Resume Fin

End Sub

' Première diapo avec un tableau de minCols à maxCols colonnes (Nothing sinon)
Private Function Rpt_DiapoAvecTableau(pres As Object, minCols As Long, maxCols As Long) As Object
    Dim sld As Object
    Dim shp As Object

    For Each sld In pres.Slides
        Set shp = Rpt_TableauNb(sld, minCols, maxCols)
        If Not shp Is Nothing Then
            Set Rpt_DiapoAvecTableau = sld
            Exit Function
        End If
    Next sld
End Function

' Premier tableau de la diapo avec minCols à maxCols colonnes (Nothing sinon)
Private Function Rpt_TableauNb(sld As Object, minCols As Long, maxCols As Long) As Object
    Dim shp As Object

    For Each shp In sld.Shapes
        If shp.HasTable And shp.Top >= 0 And shp.Left >= 0 Then          ' pas les tableaux de référence placés hors diapo
            If shp.Table.Columns.Count >= minCols And shp.Table.Columns.Count <= maxCols Then
                Set Rpt_TableauNb = shp
                Exit Function
            End If
        End If
    Next shp
End Function

' Liste des tableaux du modèle ("diapo 4 : 6 colonnes"), pour le message d'erreur
Private Function Rpt_ListeTableaux(pres As Object) As String
    Dim sld As Object
    Dim shp As Object
    Dim texte As String

    For Each sld In pres.Slides
        For Each shp In sld.Shapes
            If shp.HasTable Then texte = texte & "diapo " & sld.SlideIndex & " : " & shp.Table.Columns.Count & " colonnes" & vbCrLf
        Next shp
    Next sld
    If texte = "" Then texte = "aucun tableau"
    Rpt_ListeTableaux = texte
End Function

' Première diapo avec au moins 2 graphiques ou images d'exemple (diapo Synthèse 2/2)
Private Function Rpt_DiapoAvecGraphiques(pres As Object) As Object
    Dim sld As Object
    Dim shp As Object
    Dim n As Long

    For Each sld In pres.Slides
        n = 0
        For Each shp In sld.Shapes
            If shp.HasChart Then
                n = n + 1
            ElseIf shp.Type = 13 Then                     ' image d'exemple
                If shp.Top >= 126 And shp.Top < 460 Then n = n + 1
            End If
        Next shp
        If n >= 2 Then
            Set Rpt_DiapoAvecGraphiques = sld
            Exit Function
        End If
    Next sld
End Function

'======================================================================
' 2) VERIFICATIONS ET PARAMETRES
'======================================================================

' Vérifie que la feuille active est un Report (titres de la ligne 30)
Private Function Rpt_FeuilleValide(ws As Worksheet) As Boolean
    Dim manque As String

    Rpt_RepererColonnes ws

    If colIsin = 0 Then manque = manque & "  - un titre ""ISIN"" en ligne " & LIGNE_ENTETE_RPT & vbCrLf
    If colNomProduit = 0 Then manque = manque & "  - une colonne dont le titre est une date (le nom du produit) en ligne " & LIGNE_ENTETE_RPT & vbCrLf
    If Rpt_TrouverTitre("SOUS") = 0 Then manque = manque & "  - un titre ""Sous-Jacent"" en ligne " & LIGNE_ENTETE_RPT & vbCrLf
    If Rpt_TrouverTitre("MATURITÉ") = 0 Then manque = manque & "  - un titre ""Maturité Max"" en ligne " & LIGNE_ENTETE_RPT & vbCrLf

    If manque <> "" Then
        MsgBox "La feuille """ & ws.Name & """ n'a pas la structure d'un Report. Il manque :" & vbCrLf & manque, vbExclamation
        Rpt_FeuilleValide = False
    Else
        Rpt_FeuilleValide = True
    End If
End Function

' Lit les titres une seule fois et repère les colonnes ISIN, NomProduit et nom du produit
Private Sub Rpt_RepererColonnes(ws As Worksheet)
    Dim c As Long

    colIsin = 0
    colNomC = 0
    colNomProduit = 0
    For c = 1 To NB_COLONNES_LUES
        titresEntete(c) = UCase(Rpt_Nettoyer(Rpt_Texte(ws.Cells(LIGNE_ENTETE_RPT, c))))
        If colNomProduit = 0 Then
            If VarType(ws.Cells(LIGNE_ENTETE_RPT, c).Value) = vbDate Then colNomProduit = c
        End If
        If colIsin = 0 And titresEntete(c) = "ISIN" Then colIsin = c
        If colNomC = 0 And titresEntete(c) = "NOMPRODUIT" Then colNomC = c
    Next c
End Sub

' Première colonne dont le titre commence par "debut" (0 si absente)
Private Function Rpt_TrouverTitre(ByVal debut As String) As Long
    Dim c As Long
    Dim d As String

    d = UCase(debut)
    For c = 1 To NB_COLONNES_LUES
        If Left(titresEntete(c), Len(d)) = d Then
            Rpt_TrouverTitre = c
            Exit Function
        End If
    Next c
End Function

' Chemin du modèle : CHEMIN_MODELE_PPT, sinon le chemin mémorisé dans Config_Import,
' sinon on demande le fichier une fois et on le mémorise.
Private Function Rpt_CheminModele() As String
    Dim chemin As String
    Dim choix As Variant

    If Rpt_FichierExiste(CHEMIN_MODELE_PPT) Then
        Rpt_CheminModele = CHEMIN_MODELE_PPT
        Exit Function
    End If

    chemin = Rpt_LireParam("CHEMIN_MODELE_PPT")
    If chemin <> "" Then
        If Rpt_FichierExiste(chemin) Then
            Rpt_CheminModele = chemin
            Exit Function
        End If
    End If

    MsgBox "Le modèle PowerPoint est introuvable à l'emplacement prévu dans la macro :" & vbCrLf & CHEMIN_MODELE_PPT & vbCrLf & vbCrLf & _
           "Sélectionne le fichier ttt.pptx (son emplacement sera mémorisé dans " & NOM_FEUILLE_CONFIG_RPT & ")." & vbCrLf & _
           "Pour ne plus voir ce message, corrige la constante CHEMIN_MODELE_PPT en haut du module.", vbInformation
    choix = Application.GetOpenFilename("Présentation PowerPoint (*.pptx),*.pptx", , "Choisir le modèle de rapport")
    If VarType(choix) = vbBoolean Then Exit Function    ' annulé

    Rpt_EcrireParam "CHEMIN_MODELE_PPT", CStr(choix)
    Rpt_CheminModele = CStr(choix)
End Function

Private Function Rpt_FichierExiste(chemin As String) As Boolean
    On Error Resume Next
    If chemin <> "" Then Rpt_FichierExiste = (Dir(chemin) <> "")
    If Err.Number <> 0 Then Rpt_FichierExiste = False
    On Error GoTo 0
End Function

' Dossier de sortie (le dernier utilisé est proposé)
Private Function Rpt_ChoisirDossier() As String
    Dim dernier As String

    dernier = Rpt_LireParam("DOSSIER_RAPPORT_PPT")

    With Application.FileDialog(4)                       ' 4 = sélecteur de dossier
        .Title = "Dans quel dossier enregistrer le rapport PowerPoint ?"
        .AllowMultiSelect = False
        If dernier <> "" Then .InitialFileName = dernier & "\"
        If .Show <> -1 Then Exit Function                ' annulé
        Rpt_ChoisirDossier = .SelectedItems(1)
    End With

    Rpt_EcrireParam "DOSSIER_RAPPORT_PPT", Rpt_ChoisirDossier
End Function

Private Function Rpt_LireParam(nom As String) As String
    Dim wsC As Worksheet
    Dim i As Long, derniere As Long

    On Error Resume Next
    Set wsC = ThisWorkbook.Worksheets(NOM_FEUILLE_CONFIG_RPT)
    On Error GoTo 0
    If wsC Is Nothing Then Exit Function

    derniere = wsC.Cells(wsC.Rows.Count, "E").End(xlUp).Row
    For i = 2 To derniere
        If UCase(Rpt_Texte(wsC.Cells(i, "E"))) = UCase(nom) Then
            Rpt_LireParam = Rpt_Texte(wsC.Cells(i, "F"))
            Exit Function
        End If
    Next i
End Function

Private Sub Rpt_EcrireParam(nom As String, valeur As String)
    Dim wsC As Worksheet
    Dim i As Long, derniere As Long

    On Error Resume Next
    Set wsC = ThisWorkbook.Worksheets(NOM_FEUILLE_CONFIG_RPT)
    On Error GoTo 0

    If wsC Is Nothing Then
        Set wsC = ThisWorkbook.Worksheets.Add(After:=ThisWorkbook.Worksheets(ThisWorkbook.Worksheets.Count))
        wsC.Name = NOM_FEUILLE_CONFIG_RPT
        wsC.Range("E1:F1").Value = Array("Paramètre", "Valeur")
    End If

    derniere = wsC.Cells(wsC.Rows.Count, "E").End(xlUp).Row
    For i = 2 To derniere
        If UCase(Rpt_Texte(wsC.Cells(i, "E"))) = UCase(nom) Then
            wsC.Cells(i, "F").Value = valeur
            Exit Sub
        End If
    Next i

    wsC.Cells(derniere + 1, "E").Value = nom
    wsC.Cells(derniere + 1, "F").Value = valeur
End Sub

' Nom de feuille utilisable dans un nom de fichier
Private Function Rpt_NomPropre(nom As String) As String
    Dim c As Variant
    Rpt_NomPropre = nom
    For Each c In Array("\", "/", ":", "*", "?", """", "<", ">", "|", " ")
        Rpt_NomPropre = Replace(Rpt_NomPropre, CStr(c), "")
    Next c
End Function

'======================================================================
' 3) LECTURE DES DONNEES EXCEL
'======================================================================

' Texte affiché dans la cellule (gère les erreurs Excel et les "####")
Private Function Rpt_Texte(rng As Range) As String
    Dim v As Variant
    Dim t As String

    If IsError(rng.Value) Then Exit Function
    v = rng.Value
    If IsEmpty(v) Then Exit Function

    t = Trim(rng.Text)
    If Left(t, 1) = "#" Then                              ' colonne Excel trop étroite : on refait l'affichage
        On Error Resume Next
        If IsDate(v) Then
            t = Format(v, "dd/mm/yyyy")
        ElseIf IsNumeric(v) Then
            t = Trim(Format(v, rng.NumberFormat))
        End If
        On Error GoTo 0
    End If
    Rpt_Texte = Replace(t, Chr(10), Chr(11))             ' saut de ligne Excel -> saut de ligne PowerPoint
End Function

' Colonnes du détail à afficher, dans l'ordre de la feuille.
' La ligne 28 contient 1 (affichée) ou 0 (masquée) au-dessus de chaque colonne, de B à AN.
' La colonne du nom du produit est toujours première (l'ISIN est écrit dessous).
' Ligne 28 vide : sélection par défaut (Rpt_ColonnesParDefaut).
Private Function Rpt_ColonnesAffichees(ws As Worksheet) As Collection
    Dim colonnes As Collection
    Dim c As Long
    Dim ligneRemplie As Boolean
    Dim defaut As Variant
    Dim v As Variant

    Set colonnes = New Collection
    colonnes.Add colNomProduit

    For c = COLONNE_DEBUT_CHOIX To COLONNE_FIN_CHOIX
        v = ws.Cells(LIGNE_CHOIX_COLONNES, c).Value
        If Not IsError(v) Then
            If Not IsEmpty(v) Then
                If IsNumeric(v) Then ligneRemplie = True
            End If
        End If
    Next c

    If Not ligneRemplie Then
        For Each defaut In Rpt_ColonnesParDefaut()
            colonnes.Add CLng(defaut)
        Next defaut
    Else
        For c = COLONNE_DEBUT_CHOIX To COLONNE_FIN_CHOIX
            If c <> colIsin And c <> colNomC And c <> colNomProduit Then
                If Rpt_ColonneChoisie(ws, c) Then colonnes.Add c
            End If
        Next c
    End If

    Set Rpt_ColonnesAffichees = colonnes
End Function

' Vrai si la cellule de choix (ligne 28) de la colonne vaut 1
Private Function Rpt_ColonneChoisie(ws As Worksheet, c As Long) As Boolean
    Dim v As Variant

    v = ws.Cells(LIGNE_CHOIX_COLONNES, c).Value
    If IsError(v) Then Exit Function
    If IsEmpty(v) Then Exit Function
    If IsNumeric(v) Then Rpt_ColonneChoisie = (CDbl(v) = 1)
End Function

' Sélection par défaut (ligne 28 vide) : les colonnes du modèle, repérées par leur titre.
' La colonne VL s'appelle "VL Vente indic" ou "VL Achat, courtage inclus..." : on accepte les deux.
Private Function Rpt_ColonnesParDefaut() As Collection
    Dim titres As Variant, titre As Variant
    Dim liste As Collection
    Dim retenue(1 To NB_COLONNES_LUES) As Boolean
    Dim c As Long

    titres = Array("DATE D", "PAM", "ENCOURS INITIAL", "COUPONS RE", "VL VENTE", "VL ACHAT", "PERF. SJ", "SOUS", _
                   "COUPON FORMULE", "RAPPEL POTENTIEL", "GAIN ACT", "GAIN SI RAPPEL", "GAIN ANNUALIS", _
                   "SEUIL RAPPEL", "SEUIL COUPON", "SEUIL CAPITAL", "(CG)", "EMETTEUR")
    For Each titre In titres
        c = Rpt_TrouverTitre(CStr(titre))
        If c > 0 Then retenue(c) = True
    Next titre

    Set liste = New Collection
    For c = 1 To NB_COLONNES_LUES
        If retenue(c) And c <> colNomProduit Then liste.Add c
    Next c
    Set Rpt_ColonnesParDefaut = liste
End Function

' Titre d'une colonne dans le tableau du détail
Private Function Rpt_TitreColonne(ws As Worksheet, c As Long, dateClose As Date) As String
    Select Case c
        Case colNomProduit                                ' le titre de cette colonne est la date du rapport
            Rpt_TitreColonne = "Produit au " & Format(dateClose, "dd/mm/yyyy")
        Case Else
            Rpt_TitreColonne = Rpt_LibelleAffiche(Rpt_Nettoyer(Rpt_Texte(ws.Cells(LIGNE_ENTETE_RPT, c))))
    End Select
End Function

' Libellé d'en-tête affiché pour les titres Excel trop courts (ex. PAM)
Private Function Rpt_LibelleAffiche(titre As String) As String
    Select Case UCase(titre)
        Case "PAM": Rpt_LibelleAffiche = "Prix d'achat moyen"
        Case "GAIN ACT": Rpt_LibelleAffiche = "Gain actuel"
        Case "VL VENTE INDIC": Rpt_LibelleAffiche = "VL Vente indicative"
        Case Else: Rpt_LibelleAffiche = titre
    End Select
End Function

' Une ligne par produit : un texte par colonne affichée, puis l'ISIN en dernier.
' entetes reçoit les titres des colonnes, dans le même ordre.
Private Function Rpt_LireProduits(ws As Worksheet, dateClose As Date, ByRef entetes As Variant) As Collection
    Dim colonnes As Collection
    Dim res As Collection
    Dim ligne() As String
    Dim titres() As Variant
    Dim r As Long, derniere As Long, i As Long, nbCols As Long, colDescription As Long
    Dim isin As String

    Set colonnes = Rpt_ColonnesAffichees(ws)
    nbCols = colonnes.Count

    ReDim titres(0 To nbCols - 1)
    For i = 0 To nbCols - 1
        titres(i) = Rpt_TitreColonne(ws, CLng(colonnes(i + 1)), dateClose)
    Next i
    entetes = titres

    ' Produit capital garanti = description qui commence par "(CG)"
    Set produitsCG = CreateObject("Scripting.Dictionary")
    colDescription = 0
    For i = 1 To NB_COLONNES_LUES
        If colDescription = 0 And Left(titresEntete(i), 4) = "(CG)" Then colDescription = i
    Next i

    Set res = New Collection
    derniere = ws.Cells(ws.Rows.Count, colIsin).End(xlUp).Row
    For r = PREMIERE_LIGNE_RPT To derniere
        isin = Trim(Rpt_Texte(ws.Cells(r, colIsin)))
        If UCase(isin) = "CASH" Then Exit For             ' la ligne CASH termine la liste
        If isin <> "" And Not ws.Rows(r).Hidden Then
            ReDim ligne(0 To nbCols)
            For i = 0 To nbCols - 1
                ligne(i) = Rpt_Texte(ws.Cells(r, CLng(colonnes(i + 1))))
            Next i
            ligne(nbCols) = isin
            If colDescription > 0 Then
                If Left(UCase(Trim(Rpt_Texte(ws.Cells(r, colDescription)))), 4) = "(CG)" Then produitsCG(UCase(isin)) = True
            End If
            res.Add ligne
        End If
    Next r

    Set Rpt_LireProduits = res
End Function


' Lignes de la feuille Remboursements (créée par l'import) : titre en ligne 1, total en ligne 2,
' en-têtes en ligne 3, produits dès la ligne 4. Nothing s'il n'y en a pas.
' Les 12 colonnes du modèle sont toujours reprises ("-" si l'information est inconnue).
' Dernier élément de chaque ligne = ISIN ; le total est placé en premier.
Private Function Rpt_LireRembourses(wsReport As Worksheet, ByRef entetes As Variant) As Collection
    Dim wsR As Worksheet
    Dim nomFeuille As String, prefixe As String
    Dim colonnes As Variant
    Dim res As Collection
    Dim ligne As Variant
    Dim r As Long, j As Long, derniere As Long, nbCols As Long
    Dim titres() As Variant
    ' Une feuille par Report : préfixe (Config_Import) + nom du Report, ex. "Remb_Report2"
    prefixe = Rpt_LireParam("PREFIXE_FEUILLE_REMBOURSEMENTS")
    If prefixe = "" Then prefixe = "Remb_"
    nomFeuille = Left(prefixe & wsReport.Name, 31)

    On Error Resume Next
    Set wsR = ThisWorkbook.Worksheets(nomFeuille)
    On Error GoTo 0
    If wsR Is Nothing Then Exit Function
    If UCase(Rpt_Texte(wsR.Range("A3"))) <> "PRODUIT" Then Exit Function

    ' Dernière ligne de données (la première cellule vide de la colonne A arrête la lecture)
    derniere = 3
    For r = 4 To wsR.Cells(wsR.Rows.Count, "A").End(xlUp).Row
        If Rpt_Texte(wsR.Cells(r, 1)) = "" Then Exit For
        derniere = r
    Next r
    If derniere < 4 Then Exit Function

    ' Toujours les 12 colonnes du modèle
    colonnes = Array(1, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14)
    nbCols = UBound(colonnes) + 1

    ReDim titres(0 To nbCols - 1)
    For j = 0 To nbCols - 1
        titres(j) = Rpt_Texte(wsR.Cells(3, colonnes(j)))
        If colonnes(j) = 7 Then titres(j) = "Coupons reçus"
    Next j
    entetes = titres

    Set res = New Collection
    For r = 4 To derniere
        ReDim ligne(0 To nbCols)
        For j = 0 To nbCols - 1
            ligne(j) = Rpt_TexteRemb(wsR, r, CLng(colonnes(j)))
        Next j
        ligne(nbCols) = Rpt_Texte(wsR.Cells(r, 2))
        res.Add ligne
    Next r

    ' Ligne de total (ligne 2), affichée en premier
    ReDim ligne(0 To nbCols)
    For j = 0 To nbCols - 1
        Select Case colonnes(j)
            Case 1: ligne(j) = "TOTAL REMBOURSÉ"
            Case 7, 10, 11, 12, 13, 14
                ligne(j) = Rpt_Texte(wsR.Cells(2, colonnes(j)))
                If ligne(j) = "" Then ligne(j) = "-"
            Case Else: ligne(j) = ""
        End Select
    Next j
    ligne(nbCols) = ""
    If res.Count > 0 Then res.Add ligne, , 1 Else res.Add ligne

    Set Rpt_LireRembourses = res
End Function

' Texte d'une cellule Remboursements ("-" si inconnu)
Private Function Rpt_TexteRemb(wsR As Worksheet, r As Long, c As Long) As String
    Dim v As Variant
    Dim t As String

    t = Rpt_Texte(wsR.Cells(r, c))
    v = wsR.Cells(r, c).Value

    Select Case c
        Case 4, 12, 13, 14                                ' date d'achat, gain, performance, perf annualisée
            If t = "" Then t = "-"
        Case 5, 7                                         ' cours d'achat, coupons : 0 = inconnu
            If t = "" Then
                t = "-"
            ElseIf Not IsError(v) Then
                If IsNumeric(v) Then
                    If CDbl(v) = 0 Then t = "-"
                End If
            End If
    End Select
    Rpt_TexteRemb = t
End Function

'======================================================================
' 4) POWERPOINT : DATES ET SYNTHESE (1/2)
'======================================================================

' Remplace les dates du modèle par la date du rapport (celle de "Produit au"), sans toucher au reste du texte :
' dates (02.12.2026, 02/12/2026), dates-types (XX.XX.20XX) et mois ("Décembre 2026", "MOIS 20XX").
' Seules les zones de texte sont concernées, pas les tableaux.
Private Sub Rpt_MettreAJourDates(pres As Object, dateRapport As Date)
    Dim mois As Variant
    Dim reDate As Object
    Dim sld As Object, shp As Object
    Dim trouves As Object, trouve As Object
    Dim moisAnnee As String, texteTrouve As String, nouveau As String

    mois = Array("Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre")
    moisAnnee = mois(Month(dateRapport) - 1) & " " & Year(dateRapport)

    Set reDate = CreateObject("VBScript.RegExp")
    reDate.Global = True
    reDate.IgnoreCase = True
    reDate.Pattern = "(\d{2}|XX)[./](\d{1,2}|XX?)[./](\d{4}|20XX)" & _
                     "|\b(janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+\d{4}" & _
                     "|MOIS\s+20XX"

    For Each sld In pres.Slides
        For Each shp In sld.Shapes
            If shp.HasTextFrame Then
                Set trouves = reDate.Execute(shp.TextFrame.TextRange.Text)
                For Each trouve In trouves
                    texteTrouve = trouve.Value
                    If InStr(texteTrouve, ".") > 0 Then
                        nouveau = Format(dateRapport, "dd.mm.yyyy")
                    ElseIf InStr(texteTrouve, "/") > 0 Then
                        nouveau = Format(dateRapport, "dd/mm/yyyy")
                    Else
                        nouveau = moisAnnee
                        If texteTrouve = UCase(texteTrouve) Then nouveau = UCase(moisAnnee)
                    End If
                    Rpt_RemplacerTexte shp.TextFrame.TextRange, texteTrouve, nouveau
                Next trouve
            End If
        Next shp
    Next sld
End Sub

Private Sub Rpt_RemplacerTexte(tr As Object, ancien As String, nouveau As String)
    Dim trouve As Object
    Dim n As Long

    If ancien = nouveau Then Exit Sub
    Do
        Set trouve = tr.Replace(ancien, nouveau)
        n = n + 1
    Loop While Not trouve Is Nothing And n < 20
End Sub

' Diapo Synthèse 1/2 : les formes du modèle (cartes, tableaux, barres, notes) sont remplies, pas redessinées.
' Formes repérées par leur nom dans PowerPoint, cellules d'Excel repérées par leurs libellés
' ("Portefeuille géré", "Portefeuille en vie", "Barrières", "Position des Autocalls").
Private Sub Rpt_RemplirSynthese(sld As Object, ws As Worksheet)
    Dim ancre As Range, c As Range
    Dim topRow As Long, leftCol As Long, rightCol As Long, i As Long

    Set ancre = Rpt_Trouver(ws, "PORTEFEUILLE G", 1, 40, 10, 40)
    If ancre Is Nothing Then
        ' Plan B : libellé introuvable, la zone d'Excel est collée en image
        For i = sld.Shapes.Count To 1 Step -1
            If sld.Shapes(i).Type <> 14 Then
                If sld.Shapes(i).Top >= 126 And sld.Shapes(i).Top < 460 Then sld.Shapes(i).Delete
            End If
        Next i
        Rpt_SyntheseImage sld, ws
        Exit Sub
    End If

    topRow = ancre.Row
    leftCol = ancre.Column
    rightCol = leftCol + 8
    Set c = Rpt_Trouver(ws, "DURATION", topRow, topRow + 14, leftCol, leftCol + 14)
    If Not c Is Nothing Then rightCol = c.Column

    Rpt_SyntheseCartes sld, ws, topRow, leftCol, rightCol
    Rpt_SyntheseTableau sld, ws, topRow, leftCol, rightCol
    Rpt_SyntheseBarrieres sld, ws, topRow, leftCol, rightCol
    Rpt_SynthesePosition sld, ws, topRow, leftCol, rightCol
    Rpt_SyntheseNotes sld, ws, topRow, leftCol
End Sub

' Forme du modèle retrouvée par son nom (Nothing si absente)
Private Function Rpt_FormeNom(sld As Object, nom As String) As Object
    Dim shp As Object

    For Each shp In sld.Shapes
        If shp.Name = nom Then
            Set Rpt_FormeNom = shp
            Exit Function
        End If
    Next shp
End Function

' Forme située dans un groupe du modèle, retrouvée par son nom
Private Function Rpt_FormeDansGroupe(sld As Object, nom As String) As Object
    Dim shp As Object
    Dim i As Long

    For Each shp In sld.Shapes
        If shp.Type = 6 Then                              ' 6 = groupe
            For i = 1 To shp.GroupItems.Count
                If shp.GroupItems(i).Name = nom Then
                    Set Rpt_FormeDansGroupe = shp.GroupItems(i)
                    Exit Function
                End If
            Next i
        End If
    Next shp
End Function

' Remplace le texte du paragraphe k en gardant sa mise en forme
Private Sub Rpt_EcrireParagraphe(tr As Object, k As Long, ByVal txt As String)
    Dim par As Object
    Dim n As Long

    If tr.Paragraphs.Count < k Then Exit Sub
    Set par = tr.Paragraphs(k)
    n = Len(par.Text)
    If Right(par.Text, 1) = vbCr Then n = n - 1
    If n > 0 Then
        par.Characters(1, n).Text = txt
    Else
        par.InsertBefore txt
    End If
End Sub

' Cartes de chiffres clés : le titre du modèle est gardé, seule la valeur (2e ligne) change.
' Chaque carte reçoit la valeur d'Excel de même titre. "Evolution" disparaît si la VL du portefeuille est vide,
' et les autres cartes se répartissent sur la même largeur.
Private Sub Rpt_SyntheseCartes(sld As Object, ws As Worksheet, topRow As Long, leftCol As Long, rightCol As Long)
    Dim formes() As Object
    Dim libelles(1 To 6) As String, valeurs(1 To 6) As String
    Dim retirer() As Boolean
    Dim nbExcel As Long, nbCartes As Long, nbGardees As Long
    Dim c As Long, i As Long, j As Long, k As Long
    Dim lbl As String, valeur As String
    Dim vlVide As Boolean
    Dim tmp As Object
    Dim xDebut As Single, xFin As Single, largeurTotale As Single, ecart As Single, x As Single

    nbExcel = 0
    For c = leftCol + 1 To rightCol
        lbl = Rpt_Nettoyer(Rpt_Texte(ws.Cells(topRow, c)))
        valeur = Rpt_Nettoyer(Rpt_Texte(ws.Cells(topRow + 1, c)))
        If lbl <> "" And nbExcel < 6 Then
            nbExcel = nbExcel + 1
            libelles(nbExcel) = lbl
            valeurs(nbExcel) = valeur
        End If
    Next c

    ' Cartes du modèle, de gauche à droite
    ReDim formes(1 To 12)
    For i = 1 To sld.Shapes.Count
        If Left(sld.Shapes(i).Name, 12) = "CarteChiffre" And sld.Shapes(i).Top < 180 And nbCartes < 12 Then
            nbCartes = nbCartes + 1
            Set formes(nbCartes) = sld.Shapes(i)
        End If
    Next i
    If nbCartes = 0 Then Exit Sub
    For i = 1 To nbCartes - 1
        For j = i + 1 To nbCartes
            If formes(j).Left < formes(i).Left Then
                Set tmp = formes(i)
                Set formes(i) = formes(j)
                Set formes(j) = tmp
            End If
        Next j
    Next i

    vlVide = Rpt_VLPortefeuilleVide(ws)
    ReDim retirer(1 To nbCartes)
    For i = 1 To nbCartes
        ' Valeur d'Excel de même titre ; titre inconnu : ordre d'Excel
        k = Rpt_IndexLibelle(formes(i).TextFrame.TextRange.Paragraphs(1).Text, libelles, nbExcel)
        If k = 0 Then k = i
        If k > nbExcel Then
            retirer(i) = True                             ' pas de valeur dans Excel pour cette carte
        ElseIf Left(UCase(libelles(k)), 9) = "EVOLUTION" And vlVide Then
            retirer(i) = True                             ' pas de VL : l'évolution n'a pas de sens
        Else
            If valeurs(k) = "" Then valeurs(k) = "-"
            Rpt_EcrireParagraphe formes(i).TextFrame.TextRange, 2, valeurs(k)
            If i >= 4 Then
                ' Cartes grises : le chiffre prend la couleur du titre
                formes(i).TextFrame.TextRange.Paragraphs(2).Font.Color.RGB = formes(i).TextFrame.TextRange.Paragraphs(1).Font.Color.RGB
            End If
            If Left(UCase(libelles(k)), 9) = "EVOLUTION" Then
                If Left(valeurs(k), 1) = "-" Then
                    formes(i).TextFrame.TextRange.Paragraphs(2).Font.Color.RGB = COULEUR_ROUGE
                Else
                    formes(i).TextFrame.TextRange.Paragraphs(2).Font.Color.RGB = COULEUR_VERT_FONCE
                End If
            End If
        End If
    Next i

    ' Cartes retirées : supprimées, les autres sont réparties sur la largeur d'origine
    xDebut = formes(1).Left
    xFin = formes(nbCartes).Left + formes(nbCartes).Width
    For i = 1 To nbCartes
        If retirer(i) Then
            formes(i).Delete
        Else
            nbGardees = nbGardees + 1
            largeurTotale = largeurTotale + formes(i).Width
        End If
    Next i
    If nbGardees < nbCartes And nbGardees > 1 Then
        ecart = (xFin - xDebut - largeurTotale) / (nbGardees - 1)
        x = xDebut
        For i = 1 To nbCartes
            If Not retirer(i) Then
                formes(i).Left = x
                x = x + formes(i).Width + ecart
            End If
        Next i
    End If
End Sub

' Numéro du libellé d'Excel qui correspond au titre d'une carte (10 premiers caractères) ; 0 si aucun.
Private Function Rpt_IndexLibelle(ByVal titreCarte As String, libelles() As String, nb As Long) As Long
    Dim i As Long
    Dim cible As String

    cible = Left(UCase(Rpt_Nettoyer(Replace(Replace(titreCarte, vbCr, " "), Chr(11), " "))), 10)
    If cible = "" Then Exit Function
    For i = 1 To nb
        If Left(UCase(Rpt_Nettoyer(libelles(i))), 10) = cible Then
            Rpt_IndexLibelle = i
            Exit Function
        End If
    Next i
End Function

' Vrai si la VL du portefeuille (colonne "VL Actuelle") est vide ou à 0
Private Function Rpt_VLPortefeuilleVide(ws As Worksheet) As Boolean
    Dim entete As Range
    Dim colVL As Long, r As Long
    Dim v As Variant

    Set entete = Rpt_Trouver(ws, "POCHE", 12, 40, 4, 9)
    If entete Is Nothing Then Exit Function
    colVL = 0
    For r = entete.Column To entete.Column + 12
        If Left(UCase(Rpt_Nettoyer(Rpt_Texte(ws.Cells(entete.Row, r)))), 11) = "VL ACTUELLE" Then
            colVL = r
            Exit For
        End If
    Next r
    If colVL = 0 Then Exit Function

    For r = entete.Row + 1 To entete.Row + 12
        If UCase(Trim(Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, entete.Column))))) = "PORTEFEUILLE" Then
            v = ws.Cells(r, colVL).Value
            If IsError(v) Or IsEmpty(v) Then
                Rpt_VLPortefeuilleVide = True
            ElseIf IsNumeric(v) Then
                Rpt_VLPortefeuilleVide = (CDbl(v) = 0)
            End If
            Exit Function
        End If
    Next r
End Function

' Tableau "Portefeuille en vie", de ses titres jusqu'à "Poche Cash".
' Modèle : ligne 1 vide, ligne 2 = en-têtes (gardés), lignes suivantes = données (ajoutées ou supprimées au besoin).
Private Sub Rpt_SyntheseTableau(sld As Object, ws As Worksheet, topRow As Long, leftCol As Long, rightCol As Long)
    Dim hdr As Range, poche As Range
    Dim shp As Object, tbl As Object
    Dim hr As Long, lastR As Long, nbCols As Long, nbDonnees As Long, i As Long, j As Long, colCoupon As Long
    Dim txt As String, premier As String
    Dim estTotal As Boolean
    Dim couleurNormale As Long, couleur As Long

    Set shp = Rpt_FormeNom(sld, "TableauSynthese")
    If shp Is Nothing Then Exit Sub
    Set hdr = Rpt_Trouver(ws, "PORTEFEUILLE EN VIE", topRow, topRow + 14, leftCol, leftCol)
    If hdr Is Nothing Then Exit Sub
    hr = hdr.Row
    Set poche = Rpt_Trouver(ws, "POCHE CASH", hr + 1, hr + 14, leftCol, leftCol)
    If poche Is Nothing Then lastR = hr + 6 Else lastR = poche.Row

    Set tbl = shp.Table
    nbCols = rightCol - leftCol + 1
    If nbCols > tbl.Columns.Count Then nbCols = tbl.Columns.Count
    nbDonnees = lastR - hr

    Do While tbl.Rows.Count - 2 > nbDonnees And tbl.Rows.Count > 3
        tbl.Rows(tbl.Rows.Count).Delete
    Loop
    Do While tbl.Rows.Count - 2 < nbDonnees
        tbl.Rows.Add
    Loop

    colCoupon = 0                                         ' colonne "Coupon Formule" (par son titre)
    For j = 2 To nbCols
        If Left(UCase(Rpt_Nettoyer(tbl.Cell(2, j).Shape.TextFrame.TextRange.Text)), 14) = "COUPON FORMULE" Then colCoupon = j
    Next j

    For i = 1 To nbDonnees
        premier = UCase(Rpt_Nettoyer(Rpt_Texte(ws.Cells(hr + i, leftCol))))
        estTotal = (Left(premier, 5) = "TOTAL")
        If estTotal Then couleurNormale = COULEUR_VERT_FONCE Else couleurNormale = COULEUR_NOIR
        For j = 1 To nbCols
            txt = Rpt_Nettoyer(Rpt_Texte(ws.Cells(hr + i, leftCol + j - 1)))
            If j = 1 Then
                Rpt_EcrireLibelle tbl.Cell(i + 2, 1), txt
            Else
                couleur = couleurNormale
                If Left(txt, 1) = "-" And Rpt_EstNombre(txt) Then couleur = COULEUR_ROUGE
                If COUPONS_EN_BLEU And j = colCoupon Then couleur = COULEUR_BLEU   ' même bleu que le détail
                Rpt_EcrireChiffre tbl.Cell(i + 2, j), txt, couleur
            End If
        Next j
    Next i
End Sub

' Libellé de ligne : si la cellule a deux paragraphes ("Actions" puis "(Non Garanti)" en italique), le texte est coupé au premier "(".
Private Sub Rpt_EcrireLibelle(cel As Object, txt As String)
    Dim tr As Object
    Dim p As Long
    Dim ligne1 As String, ligne2 As String

    Set tr = cel.Shape.TextFrame.TextRange
    If tr.Paragraphs.Count >= 2 Then
        p = InStr(txt, "(")
        If p > 1 Then
            ligne1 = Trim(Left(txt, p - 1))
            ligne2 = Mid(txt, p)
        Else
            ligne1 = txt
            ligne2 = ""
        End If
        Rpt_EcrireParagraphe tr, 1, ligne1
        Rpt_EcrireParagraphe tr, 2, ligne2
    Else
        Rpt_EcrireParagraphe tr, 1, txt
    End If
End Sub

' Chiffre du tableau de synthèse : Lato 9 gras, centré
Private Sub Rpt_EcrireChiffre(cel As Object, txt As String, couleur As Long)
    With cel.Shape.TextFrame.TextRange
        .Text = txt
        .Font.Name = "Lato"
        .Font.Size = 9
        .Font.Bold = True
        .Font.Color.RGB = couleur
        .ParagraphFormat.Alignment = 2
    End With
End Sub

' Barrières : tableau (seuils en pire / moyenne / meilleur) et titre "Périmètre Equity Autocall (N Produits)".
Private Sub Rpt_SyntheseBarrieres(sld As Object, ws As Worksheet, topRow As Long, leftCol As Long, rightCol As Long)
    Dim rb As Range, c As Range
    Dim noms As Variant
    Dim cols(0 To 2) As Long
    Dim lignes As Collection
    Dim br As Long, k As Long, m As Long, r As Long, i As Long, j As Long, tmp As Long
    Dim titre As String, txt As String
    Dim shp As Object, tbl As Object, forme As Object

    Set rb = Rpt_Trouver(ws, "BARRI", topRow, topRow + 40, leftCol, leftCol)
    If rb Is Nothing Then Exit Sub
    br = rb.Row

    ' Titres des 3 colonnes : Pire / Moyenne / Meilleur (anciennement Worst / Moy / Best)
    noms = Array(Array("PIRE", "WORST"), Array("MOY"), Array("MEILLEUR", "BEST"))
    For k = 0 To 2
        Set c = Nothing
        For m = 0 To UBound(noms(k))
            If c Is Nothing Then Set c = Rpt_Trouver(ws, CStr(noms(k)(m)), br, br + 2, leftCol + 1, rightCol)
        Next m
        If c Is Nothing Then Exit Sub
        cols(k) = c.Column
    Next k
    For i = 0 To 1                                        ' colonnes dans l'ordre où elles apparaissent dans la feuille
        For j = i + 1 To 2
            If cols(j) < cols(i) Then
                tmp = cols(i): cols(i) = cols(j): cols(j) = tmp
            End If
        Next j
    Next i

    Set lignes = New Collection
    For r = br + 1 To br + 10
        If Left(UCase(Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, leftCol)))), 5) = "SEUIL" Then lignes.Add r
    Next r

    ' Titre du bloc de droite
    titre = ""
    Set c = Rpt_TrouverContient(ws, "EQUITY", br, br + 1, leftCol + 1, rightCol)
    If Not c Is Nothing Then titre = Rpt_Nettoyer(Rpt_Texte(c))
    If titre <> "" Then
        titre = Replace(titre, "Pdts", "Produits")
        titre = Replace(titre, "(1 Produits", "(1 Produit")
        For Each forme In sld.Shapes
            If Left(forme.Name, 12) = "CarteChiffre" And forme.Top >= 180 Then forme.TextFrame.TextRange.Text = titre
        Next forme
    End If

    Set shp = Rpt_FormeNom(sld, "TableauBarrieres")
    If shp Is Nothing Or lignes.Count = 0 Then Exit Sub
    Set tbl = shp.Table
    Do While tbl.Rows.Count - 1 > lignes.Count And tbl.Rows.Count > 2
        tbl.Rows(tbl.Rows.Count).Delete
    Loop
    Do While tbl.Rows.Count - 1 < lignes.Count
        tbl.Rows.Add
    Loop

    For i = 1 To lignes.Count
        r = lignes(i)
        tbl.Cell(i + 1, 1).Shape.TextFrame.TextRange.Text = Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, leftCol)))
        For j = 0 To 2
            txt = Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, cols(j))))
            tbl.Cell(i + 1, j + 2).Shape.TextFrame.TextRange.Text = txt
            ' Vert si négatif, rouge si positif (comme dans Excel)
            If Rpt_EstNombre(txt) Then
                If Rpt_Valeur(txt) < 0 Then
                    tbl.Cell(i + 1, j + 2).Shape.TextFrame.TextRange.Font.Color.RGB = COULEUR_VERT
                ElseIf Rpt_Valeur(txt) > 0 Then
                    tbl.Cell(i + 1, j + 2).Shape.TextFrame.TextRange.Font.Color.RGB = COULEUR_ROUGE
                End If
            End If
        Next j
    Next i
End Sub

' Position des autocalls : texte "N produits (x %)" et largeur de barre pour chaque ligne du modèle.
' Les lignes absentes d'Excel sont masquées.
Private Sub Rpt_SynthesePosition(sld As Object, ws As Worksheet, topRow As Long, leftCol As Long, rightCol As Long)
    Dim pc As Range
    Dim lignes As Collection
    Dim r As Long, i As Long, p As Long, q As Long, deuxPoints As Long
    Dim t As String, reste As String
    Dim pct As Double
    Dim it As Variant
    Dim fond As Object, barre As Object, valeur As Object, groupe As Object, etiquette As Object
    Dim visible As Long

    Set pc = Rpt_Trouver(ws, "POSITION DES AUTOCALLS", topRow, topRow + 30, leftCol, rightCol)
    If pc Is Nothing Then Exit Sub

    Set lignes = New Collection
    For r = pc.Row + 1 To pc.Row + 6
        t = Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, pc.Column)))
        If t <> "" Then
            deuxPoints = InStrRev(t, ":")
            If deuxPoints > 0 Then reste = Trim(Mid(t, deuxPoints + 1)) Else reste = ""
            pct = 0
            p = InStr(reste, "(")
            q = InStr(reste, "%")
            If p > 0 And q > p Then pct = Val(Replace(Mid(reste, p + 1, q - p - 1), ",", "."))
            lignes.Add Array(Rpt_AjouterProduits(reste), pct)
        End If
    Next r

    For i = 1 To 4
        Set fond = Rpt_FormeDansGroupe(sld, "PosFond" & i)
        Set barre = Rpt_FormeDansGroupe(sld, "PosBarre" & i)
        Set valeur = Rpt_FormeDansGroupe(sld, "PosValeur" & i)
        Set etiquette = Rpt_FormeDansGroupe(sld, "PosLabel" & i)
        If i <= lignes.Count Then
            visible = -1
            it = lignes(i)
            If Not valeur Is Nothing Then valeur.TextFrame.TextRange.Text = CStr(it(0))
            If Not fond Is Nothing Then
                If barre Is Nothing And (it(1) > 0 Or (i = 4 And Val(CStr(it(0))) > 0)) Then
                    ' Pas de barre dans le modèle pour cette ligne : on en ajoute une en rouge
                    Set barre = sld.Shapes.AddShape(1, fond.Left, fond.Top, fond.Width * Rpt_LargeurPct(CDbl(it(1))) / 100, fond.Height)
                    barre.Name = "PosBarre" & i
                    barre.Fill.ForeColor.RGB = COULEUR_ROUGE
                    barre.Line.Visible = 0
                ElseIf Not barre Is Nothing Then
                    If it(1) > 0 Or (i = 4 And Val(CStr(it(0))) > 0) Then
                        barre.Visible = -1
                        barre.Width = fond.Width * Rpt_LargeurPct(CDbl(it(1))) / 100
                    Else
                        barre.Visible = 0
                    End If
                End If
                ' 4e ligne (sous le seuil capital) : barre rouge dès qu'il y a un produit
                If i = 4 And Val(CStr(it(0))) > 0 Then
                    If Not barre Is Nothing Then
                        barre.Fill.Visible = -1
                        barre.Fill.Solid
                        barre.Fill.ForeColor.RGB = COULEUR_ROUGE
                    End If
                End If
            End If
        Else
            visible = 0
        End If
        If visible = 0 Then                               ' ligne absente d'Excel : on la masque
            If Not valeur Is Nothing Then valeur.Visible = 0
            If Not fond Is Nothing Then fond.Visible = 0
            If Not barre Is Nothing Then barre.Visible = 0
            If Not etiquette Is Nothing Then etiquette.Visible = 0
        End If
    Next i
End Sub

' Largeur de barre en % (3 % minimum pour rester visible)
Private Function Rpt_LargeurPct(pct As Double) As Double
    If pct <= 0 Then Rpt_LargeurPct = 3 Else Rpt_LargeurPct = pct
End Function

' "3 (100%)" devient "3 produits (100%)", "0" devient "0 produit"
Private Function Rpt_AjouterProduits(ByVal texte As String) As String
    Dim n As Long, i As Long
    Dim chiffres As String, reste As String

    Rpt_AjouterProduits = texte
    If InStr(LCase(texte), "produit") > 0 Then Exit Function
    For i = 1 To Len(texte)
        If Mid(texte, i, 1) Like "[0-9]" Then chiffres = chiffres & Mid(texte, i, 1) Else Exit For
    Next i
    If chiffres = "" Then Exit Function
    n = CLng(chiffres)
    reste = Mid(texte, Len(chiffres) + 1)
    If n > 1 Then
        Rpt_AjouterProduits = chiffres & " produits" & reste
    Else
        Rpt_AjouterProduits = chiffres & " produit" & reste
    End If
End Function

' Notes de bas de tableau : chaque ligne d'Excel commençant par "(" remplace le paragraphe du modèle de même référence.
Private Sub Rpt_SyntheseNotes(sld As Object, ws As Worksheet, topRow As Long, leftCol As Long)
    Dim rb As Range
    Dim forme As Object
    Dim r As Long, cc As Long, k As Long, fin As Long
    Dim t As String, reference As String
    Dim tr As Object

    Set rb = Rpt_Trouver(ws, "BARRI", topRow, topRow + 40, leftCol, leftCol)
    If rb Is Nothing Then Exit Sub
    Set forme = Rpt_FormeNom(sld, "NotesSynthese")
    If forme Is Nothing Then Exit Sub
    Set tr = forme.TextFrame.TextRange

    For r = rb.Row + 1 To rb.Row + 14
        For cc = leftCol To leftCol + 3
            t = Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, cc)))
            If Left(t, 1) = "(" Then
                fin = InStr(t, ")")
                If fin > 1 Then
                    reference = Left(t, fin)
                    For k = 1 To tr.Paragraphs.Count
                        If Left(Trim(tr.Paragraphs(k).Text), Len(reference)) = reference Then
                            Rpt_EcrireParagraphe tr, k, t
                            Exit For
                        End If
                    Next k
                End If
                Exit For
            End If
        Next cc
    Next r
End Sub

' Plan B : la zone U8:AC28 collée en image
Private Sub Rpt_SyntheseImage(sld As Object, ws As Worksheet)
    Dim shp As Object
    Dim echelle As Single

    ws.Activate
    Set shp = Rpt_CollerImage(sld, ws.Range("U8:AC28"))
    shp.Name = "SyntheseExcel"
    shp.LockAspectRatio = -1
    echelle = 864.6 / shp.Width
    If 236 / shp.Height < echelle Then echelle = 236 / shp.Height
    shp.Width = shp.Width * echelle
    shp.Left = 46.2 + (864.6 - shp.Width) / 2
    shp.Top = 168
End Sub

' Colle une plage Excel dans la diapo en image (vectorielle, sinon bitmap)
Private Function Rpt_CollerImage(sld As Object, zone As Range) As Object
    Dim rng As Object
    Dim essai As Long

    On Error Resume Next
    For essai = 1 To 3
        Err.Clear
        zone.CopyPicture 1, -4147                         ' tel qu'affiché à l'écran, image vectorielle
        DoEvents
        Set rng = sld.Shapes.PasteSpecial(2)              ' 2 = métafichier amélioré (net à toute taille)
        If Err.Number = 0 Then
            Set Rpt_CollerImage = rng.Item(1)
            Exit Function
        End If
        Application.Wait Now + TimeSerial(0, 0, 1)
    Next essai

    Err.Clear                                             ' plan B : image bitmap
    zone.CopyPicture 1, 2
    DoEvents
    Set rng = sld.Shapes.PasteSpecial(1)
    If Err.Number = 0 Then
        Set Rpt_CollerImage = rng.Item(1)
        Exit Function
    End If
    On Error GoTo 0

    Err.Raise 513, , "Impossible de coller la zone de synthèse (" & zone.Address(False, False) & ")"
End Function

'======================================================================
' 5) POWERPOINT : GRAPHIQUES (diapo Synthèse 2/2)
'======================================================================

' Les graphiques d'Excel sont repris tels quels. Chaque image d'exemple du modèle sert d'emplacement :
' le graphique est collé à sa position et à sa taille, puis l'image est supprimée (ordre de lecture).
' Sans image d'exemple, les graphiques sont rangés en grille centrée.
Private Sub Rpt_RemplirGraphiques(sld As Object, ws As Worksheet)
    Dim graphiques As Collection
    Dim shp As Object
    Dim nbGraphiques As Long, nbEmplacements As Long, i As Long, j As Long, k As Long
    Dim cle(1 To 12) As Double
    Dim noms(1 To 12) As String
    Dim gauche(1 To 12) As Single, haut(1 To 12) As Single, largeur(1 To 12) As Single, hauteur(1 To 12) As Single
    Dim tmpD As Double, tmpS As Single, tmpN As String
    Dim nbColonnes As Long, nbLignes As Long, ligne As Long, positionDansLigne As Long, nbDansCetteLigne As Long, numero As Long
    Dim largeurBloc As Single, hauteurBloc As Single, largeurLigne As Single
    Dim x As Single, y As Single

    Set graphiques = Rpt_ListerGraphiques(ws)
    nbGraphiques = graphiques.Count
    If nbGraphiques = 0 Then Exit Sub

    ' Emplacements = images d'exemple du modèle
    For Each shp In sld.Shapes
        If shp.Type = 13 And shp.Top >= 126 And shp.Top < 460 And nbEmplacements < 12 Then
            nbEmplacements = nbEmplacements + 1
            noms(nbEmplacements) = shp.Name
            gauche(nbEmplacements) = shp.Left
            haut(nbEmplacements) = shp.Top
            largeur(nbEmplacements) = shp.Width
            hauteur(nbEmplacements) = shp.Height
            cle(nbEmplacements) = Int(shp.Top / 30) * 10000 + shp.Left        ' une rangée = images à moins de 30 pt d'écart
        End If
    Next shp

    If nbEmplacements > 0 Then
        For i = 1 To nbEmplacements - 1                   ' tri : haut vers bas, puis gauche vers droite
            For j = i + 1 To nbEmplacements
                If cle(j) < cle(i) Then
                    tmpD = cle(i): cle(i) = cle(j): cle(j) = tmpD
                    tmpN = noms(i): noms(i) = noms(j): noms(j) = tmpN
                    tmpS = gauche(i): gauche(i) = gauche(j): gauche(j) = tmpS
                    tmpS = haut(i): haut(i) = haut(j): haut(j) = tmpS
                    tmpS = largeur(i): largeur(i) = largeur(j): largeur(j) = tmpS
                    tmpS = hauteur(i): hauteur(i) = hauteur(j): hauteur(j) = tmpS
                End If
            Next j
        Next i

        For k = 1 To nbGraphiques
            If k <= nbEmplacements Then
                Rpt_PlacerGraphique sld, graphiques(k), gauche(k), haut(k), largeur(k), hauteur(k)
                sld.Shapes(sld.Shapes.Count).Name = "Graphique" & k
            End If
        Next k
        For i = 1 To nbEmplacements                       ' les images d'exemple disparaissent
            Set shp = Rpt_FormeNom(sld, noms(i))
            If Not shp Is Nothing Then shp.Delete
        Next i
        Exit Sub
    End If

    ' Plan B : pas d'image d'exemple, grille centrée
    If nbGraphiques = 1 Then
        nbColonnes = 1
    ElseIf nbGraphiques <= 4 Then
        nbColonnes = 2
    Else
        nbColonnes = 3
    End If
    nbLignes = (nbGraphiques + nbColonnes - 1) \ nbColonnes

    hauteurBloc = (H_GRAPH - (nbLignes - 1) * ECART_GRAPHIQUES) / nbLignes
    largeurBloc = hauteurBloc * RATIO_BLOC_GRAPHIQUE
    If nbColonnes * largeurBloc + (nbColonnes - 1) * ECART_GRAPHIQUES > LARGEUR_UTILE Then
        largeurBloc = (LARGEUR_UTILE - (nbColonnes - 1) * ECART_GRAPHIQUES) / nbColonnes
    End If

    numero = 0
    For ligne = 1 To nbLignes
        nbDansCetteLigne = nbColonnes
        If nbGraphiques - numero < nbColonnes Then nbDansCetteLigne = nbGraphiques - numero
        largeurLigne = nbDansCetteLigne * largeurBloc + (nbDansCetteLigne - 1) * ECART_GRAPHIQUES
        x = X_GAUCHE + (LARGEUR_UTILE - largeurLigne) / 2
        y = Y_GRAPH + (ligne - 1) * (hauteurBloc + ECART_GRAPHIQUES)

        For positionDansLigne = 1 To nbDansCetteLigne
            numero = numero + 1
            Rpt_PlacerGraphique sld, graphiques(numero), x, y, largeurBloc, hauteurBloc
            x = x + largeurBloc + ECART_GRAPHIQUES
        Next positionDansLigne
    Next ligne
End Sub

' Graphiques de la feuille, en ordre de lecture (6 au maximum)
Private Function Rpt_ListerGraphiques(ws As Worksheet) As Collection
    Dim liste As Collection
    Dim co As ChartObject
    Dim tous() As ChartObject
    Dim n As Long, i As Long, j As Long
    Dim tmp As ChartObject
    Dim apres As Boolean

    Set liste = New Collection
    n = ws.ChartObjects.Count
    If n = 0 Then
        Set Rpt_ListerGraphiques = liste
        Exit Function
    End If

    ReDim tous(1 To n)
    i = 0
    For Each co In ws.ChartObjects
        i = i + 1
        Set tous(i) = co
    Next co

    For i = 1 To n - 1                                    ' tri : une rangée = graphiques à moins de 30 pt de différence
        For j = i + 1 To n
            If Abs(tous(j).Top - tous(i).Top) < 30 Then
                apres = (tous(j).Left < tous(i).Left)
            Else
                apres = (tous(j).Top < tous(i).Top)
            End If
            If apres Then
                Set tmp = tous(i)
                Set tous(i) = tous(j)
                Set tous(j) = tmp
            End If
        Next j
    Next i

    For i = 1 To n
        If liste.Count < MAX_GRAPHIQUES Then liste.Add tous(i)
    Next i
    Set Rpt_ListerGraphiques = liste
End Function

' Copie un graphique Excel dans la diapo à la taille demandée : il est redimensionné dans Excel, copié en image
' vectorielle, puis remis à sa taille d'origine. Fond blanc plein (certains graphiques sont transparents).
Private Sub Rpt_PlacerGraphique(sld As Object, co As ChartObject, x As Single, y As Single, w As Single, h As Single)
    Dim largeurOrigine As Single, hauteurOrigine As Single, agrandissement As Double
    Dim shp As Object, rng As Object
    Dim essai As Long
    Dim fichier As String

    largeurOrigine = co.Width
    hauteurOrigine = co.Height
    agrandissement = Sqr(w * h / (largeurOrigine * hauteurOrigine))

    On Error Resume Next
    co.Width = w / agrandissement
    co.Height = h / agrandissement

    For essai = 1 To 3
        Err.Clear
        co.Copy
        DoEvents
        Set rng = sld.Shapes.PasteSpecial(2)              ' 2 = image métafichier (nette à toute taille)
        If Err.Number = 0 Then
            Set shp = rng.Item(1)
            Exit For
        End If
        Application.Wait Now + TimeSerial(0, 0, 1)
    Next essai

    If shp Is Nothing Then                                ' plan B : export PNG
        Err.Clear
        fichier = Environ("TEMP") & "\rpt_graphique_" & Format(Now, "hhnnss") & "_" & Int(Rnd * 10000) & ".png"
        co.Chart.Export fichier, "PNG"
        Set shp = sld.Shapes.AddPicture(fichier, 0, -1, x, y)
        Kill fichier
    End If

    co.Width = largeurOrigine                             ' le graphique d'Excel retrouve sa taille
    co.Height = hauteurOrigine
    On Error GoTo 0

    If shp Is Nothing Then Err.Raise 513, , "Impossible de copier le graphique """ & co.Name & """ dans la diapo."

    On Error Resume Next
    shp.Fill.Visible = -1                                 ' fond blanc (certains graphiques d'Excel sont transparents)
    shp.Fill.Solid
    shp.Fill.ForeColor.RGB = COULEUR_BLANC
    shp.Fill.Transparency = 0
    On Error GoTo 0

    shp.LockAspectRatio = 0
    shp.Left = x
    shp.Top = y
    shp.Width = w
    shp.Height = h
End Sub

'======================================================================
' 6) POWERPOINT : TABLEAUX PAGINES (DETAIL PRODUITS ET REMBOURSES)
'======================================================================

' Sous-titre "Au jj.mm.aaaa", avec "(i/N)" s'il y a plusieurs pages
Private Sub Rpt_SousTitre(sld As Object, dateRapport As Date, numero As Long, total As Long)
    Dim shp As Object
    Dim t As String

    t = "Au " & Format(dateRapport, "dd.mm.yyyy")
    If total > 1 Then t = t & " (" & numero & "/" & total & ")"
    For Each shp In sld.Shapes
        If shp.HasTextFrame Then
            If shp.Top < 140 Then
                If Left(shp.TextFrame.TextRange.Text, 3) = "Au " Then
                    shp.TextFrame.TextRange.Text = t
                    Exit Sub
                End If
            End If
        End If
    Next shp
End Sub

' Clé d'une colonne déduite de son titre : reconnaît la même colonne dans le modèle ("Prix d'achat moyen")
' et dans Excel ("PAM"). Un titre inconnu sert de clé.
Private Function Rpt_CleColonne(ByVal titre As String) As String
    Dim t As String

    t = UCase(Rpt_Nettoyer(titre))
    Select Case True
        Case Left(t, 6) = "DATE D": Rpt_CleColonne = "DATE_ACHAT"
        Case t = "PAM" Or Left(t, 6) = "PRIX D": Rpt_CleColonne = "PAM"
        Case Left(t, 15) = "ENCOURS INITIAL": Rpt_CleColonne = "ENCOURS_INITIAL"
        Case Left(t, 10) = "COUPONS RE": Rpt_CleColonne = "COUPONS_RECUS"
        Case Left(t, 2) = "VL": Rpt_CleColonne = "VL"
        Case Left(t, 8) = "PERF. SJ": Rpt_CleColonne = "PERF_SJ"
        Case Left(t, 4) = "SOUS": Rpt_CleColonne = "SOUS_JACENT"
        Case Left(t, 14) = "COUPON FORMULE": Rpt_CleColonne = "COUPON_FORMULE"
        Case Left(t, 16) = "RAPPEL POTENTIEL": Rpt_CleColonne = "RAPPEL_POTENTIEL"
        Case Left(t, 8) = "GAIN ACT": Rpt_CleColonne = "GAIN_ACTUEL"
        Case Left(t, 14) = "GAIN SI RAPPEL": Rpt_CleColonne = "GAIN_SI_RAPPEL"
        Case Left(t, 13) = "GAIN ANNUALIS": Rpt_CleColonne = "GAIN_ANNUALISE"
        Case Left(t, 12) = "SEUIL RAPPEL": Rpt_CleColonne = "SEUIL_RAPPEL"
        Case Left(t, 12) = "SEUIL COUPON": Rpt_CleColonne = "SEUIL_COUPON"
        Case Left(t, 13) = "SEUIL CAPITAL": Rpt_CleColonne = "SEUIL_CAPITAL"
        Case Left(t, 4) = "(CG)": Rpt_CleColonne = "DESCRIPTION"
        Case Left(t, 8) = "EMETTEUR": Rpt_CleColonne = "EMETTEUR"
        Case Else: Rpt_CleColonne = t
    End Select
End Function

' Tableau d'une diapo du modèle ("TableauRapport"), sinon le premier tableau de la bonne taille
Private Function Rpt_TableauRapport(sld As Object, mode As String) As Object
    Dim shp As Object

    Set shp = Rpt_FormeNom(sld, "TableauRapport")
    If Not shp Is Nothing Then
        If shp.HasTable Then
            Set Rpt_TableauRapport = shp
            Exit Function
        End If
    End If
    If mode = "DETAIL" Then
        Set Rpt_TableauRapport = Rpt_TableauNb(sld, COLS_DETAIL_MIN, COLS_DETAIL_MAX)
    Else
        Set Rpt_TableauRapport = Rpt_TableauNb(sld, COLS_REMB_MIN, COLS_REMB_MAX)
    End If
End Function

' Adapte le tableau du modèle aux colonnes choisies. Retourne, pour chaque colonne du tableau, son numéro dans "entetes".
'   DETAIL : colonnes non choisies supprimées, colonnes choisies absentes du modèle ajoutées, largeur totale conservée,
'            traits verticaux repositionnés, 1re colonne = "Produit au jj/mm/aaaa".
'   REMB   : les 12 colonnes du modèle sont conservées.
Private Function Rpt_AdapterColonnes(shp As Object, entetes As Variant, mode As String) As Long()
    Dim tbl As Object
    Dim mapCol() As Long
    Dim utilise() As Boolean
    Dim cleSel() As String
    Dim gardees As Variant
    Dim nbSel As Long, nbTbl As Long, i As Long, j As Long, k As Long, pos As Long
    Dim cle As String
    Dim largeurAvant As Single, largeurApres As Single, somme As Single
    Dim garder As Boolean

    Set tbl = shp.Table
    nbSel = UBound(entetes) + 1
    nbTbl = tbl.Columns.Count

    For j = 1 To nbTbl
        largeurAvant = largeurAvant + tbl.Columns(j).Width
    Next j
    For i = 2 To tbl.Rows.Count
        somme = somme + tbl.Rows(i).Height
    Next i
    If tbl.Rows.Count > 1 Then hauteurLigneModele = somme / (tbl.Rows.Count - 1)

    ReDim mapCol(1 To nbTbl + nbSel + 2)
    ReDim utilise(1 To nbSel + 1)
    ReDim cleSel(1 To nbSel)

    If mode = "REMB" Then
        If nbSel = 7 And nbTbl = 12 Then
            gardees = Array(1, 2, 5, 6, 7, 8, 9)         ' Produit, Nominal, Coupons reçus, Date remb., Cours remb., Montant brut, Total reçu
            For j = nbTbl To 1 Step -1
                garder = False
                For k = 0 To UBound(gardees)
                    If gardees(k) = j Then garder = True
                Next k
                If Not garder Then tbl.Columns(j).Delete
            Next j
            nbTbl = tbl.Columns.Count
        End If
        For j = 1 To nbTbl
            If j <= nbSel Then mapCol(j) = j
        Next j
    Else
        For i = 1 To nbSel
            cleSel(i) = Rpt_CleColonne(CStr(entetes(i - 1)))
        Next i
        mapCol(1) = 1
        utilise(1) = True
        For j = 2 To nbTbl
            cle = Rpt_CleColonne(tbl.Cell(1, j).Shape.TextFrame.TextRange.Text)
            For i = 2 To nbSel
                If Not utilise(i) Then
                    If cleSel(i) = cle Then
                        mapCol(j) = i
                        utilise(i) = True
                        Exit For
                    End If
                End If
            Next i
        Next j

        For j = nbTbl To 2 Step -1                        ' colonnes du modèle non choisies : supprimées
            If mapCol(j) = 0 Then
                tbl.Columns(j).Delete
                For k = j To nbTbl - 1
                    mapCol(k) = mapCol(k + 1)
                Next k
                mapCol(nbTbl) = 0
                nbTbl = nbTbl - 1
            End If
        Next j

        For i = 2 To nbSel                                ' colonnes choisies absentes du modèle : ajoutées
            If Not utilise(i) Then
                pos = 2
                For j = 2 To nbTbl
                    If mapCol(j) < i Then pos = j + 1
                Next j
                If pos > nbTbl Then tbl.Columns.Add Else tbl.Columns.Add pos
                For k = nbTbl To pos Step -1
                    mapCol(k + 1) = mapCol(k)
                Next k
                mapCol(pos) = i
                nbTbl = nbTbl + 1
                Rpt_FormaterColonneAjoutee tbl, pos, CStr(entetes(i - 1))
            End If
        Next i

        tbl.Cell(1, 1).Shape.TextFrame.TextRange.Text = CStr(entetes(0))
    End If

    If tbl.Columns.Count <> nbTbl Then nbTbl = tbl.Columns.Count
    largeurApres = 0
    For j = 1 To nbTbl
        largeurApres = largeurApres + tbl.Columns(j).Width
    Next j
    If largeurApres > 0 And Abs(largeurApres - largeurAvant) > 0.5 Then
        For j = 1 To nbTbl
            tbl.Columns(j).Width = tbl.Columns(j).Width * largeurAvant / largeurApres
        Next j
    End If

    If mode <> "REMB" Then Rpt_PlacerSeparateurs tbl

    Rpt_AdapterColonnes = mapCol
End Function

' Traits verticaux du détail : deux seulement, placés d'après les titres :
'   avant "VL Vente / VL Achat" (ou "Perf. Sj." sans VL) et avant "Sous-Jacent".
' Tous les autres sont effacés. Style (couleur, épaisseur) repris du modèle, en-tête et corps séparément.
Private Sub Rpt_PlacerSeparateurs(tbl As Object)
    Dim couleurEnt As Long, couleurCorps As Long
    Dim epaisseurEnt As Single, epaisseurCorps As Single
    Dim j As Long, i As Long, cote As Long, nbCol As Long
    Dim cle As String
    Dim colVL As Long, colPerf As Long, colSJ As Long
    Dim avant(1 To 2) As Long, k As Long

    nbCol = tbl.Columns.Count
    couleurEnt = COULEUR_TRAIT: epaisseurEnt = 1
    couleurCorps = COULEUR_TRAIT: epaisseurCorps = 1

    On Error Resume Next
    For j = 1 To nbCol                                    ' style relevé sur le premier trait vertical visible du modèle
        For cote = 2 To 4 Step 2
            If tbl.Cell(1, j).Borders(cote).Visible And tbl.Cell(1, j).Borders(cote).Weight > 0 Then
                couleurEnt = tbl.Cell(1, j).Borders(cote).ForeColor.RGB
                epaisseurEnt = tbl.Cell(1, j).Borders(cote).Weight
            End If
            If tbl.Rows.Count > 1 Then
                If tbl.Cell(2, j).Borders(cote).Visible And tbl.Cell(2, j).Borders(cote).Weight > 0 Then
                    couleurCorps = tbl.Cell(2, j).Borders(cote).ForeColor.RGB
                    epaisseurCorps = tbl.Cell(2, j).Borders(cote).Weight
                End If
            End If
        Next cote
    Next j
    Err.Clear
    On Error GoTo 0

    For j = 1 To nbCol                                    ' 1) on efface tous les traits verticaux
        For i = 1 To tbl.Rows.Count
            Rpt_EffacerBordure tbl.Cell(i, j), 2
            Rpt_EffacerBordure tbl.Cell(i, j), 4
        Next i
        cle = Rpt_CleColonne(tbl.Cell(1, j).Shape.TextFrame.TextRange.Text)
        If cle = "VL" Then colVL = j
        If cle = "PERF_SJ" Then colPerf = j
        If cle = "SOUS_JACENT" Then colSJ = j
    Next j

    If colVL > 0 Then avant(1) = colVL Else avant(1) = colPerf
    avant(2) = colSJ

    For k = 1 To 2                                        ' 2) on retrace les deux traits
        If avant(k) > 1 Then
            For i = 1 To tbl.Rows.Count
                If i = 1 Then
                    Rpt_TracerBordure tbl.Cell(i, avant(k)), 2, couleurEnt, epaisseurEnt
                    Rpt_TracerBordure tbl.Cell(i, avant(k) - 1), 4, couleurEnt, epaisseurEnt
                Else
                    Rpt_TracerBordure tbl.Cell(i, avant(k)), 2, couleurCorps, epaisseurCorps
                    Rpt_TracerBordure tbl.Cell(i, avant(k) - 1), 4, couleurCorps, epaisseurCorps
                End If
            Next i
        End If
    Next k
End Sub

Private Sub Rpt_TracerBordure(cel As Object, cote As Long, couleur As Long, epaisseur As Single)
    On Error Resume Next
    With cel.Borders(cote)
        .Visible = -1
        .Transparency = 0
        .ForeColor.RGB = couleur
        .Weight = epaisseur
    End With
    Err.Clear
    On Error GoTo 0
End Sub

Private Sub Rpt_EffacerBordure(cel As Object, cote As Long)
    On Error Resume Next
    cel.Borders(cote).Visible = 0
    cel.Borders(cote).Transparency = 1
    Err.Clear
    On Error GoTo 0
End Sub

' Copie la mise en forme d'une cellule vers une autre (PowerPoint n'en copie pas pour une ligne ou colonne ajoutée) :
' fond, marges, alignement, bordures, police de chaque paragraphe. Le texte d'exemple est copié aussi.
Private Sub Rpt_CopierFormatCellule(src As Object, dst As Object)
    Dim k As Long, p As Long, nbPar As Long

    On Error Resume Next
    dst.Shape.TextFrame.TextRange.Text = src.Shape.TextFrame.TextRange.Text
    dst.Shape.TextFrame.MarginLeft = src.Shape.TextFrame.MarginLeft
    dst.Shape.TextFrame.MarginRight = src.Shape.TextFrame.MarginRight
    dst.Shape.TextFrame.MarginTop = src.Shape.TextFrame.MarginTop
    dst.Shape.TextFrame.MarginBottom = src.Shape.TextFrame.MarginBottom
    dst.Shape.TextFrame.VerticalAnchor = src.Shape.TextFrame.VerticalAnchor
    dst.Shape.Fill.Solid
    dst.Shape.Fill.ForeColor.RGB = src.Shape.Fill.ForeColor.RGB

    nbPar = src.Shape.TextFrame.TextRange.Paragraphs.Count
    For p = 1 To nbPar
        With dst.Shape.TextFrame.TextRange.Paragraphs(p)
            .Font.Name = src.Shape.TextFrame.TextRange.Paragraphs(p).Font.Name
            .Font.Size = src.Shape.TextFrame.TextRange.Paragraphs(p).Font.Size
            .Font.Bold = src.Shape.TextFrame.TextRange.Paragraphs(p).Font.Bold
            .Font.Italic = src.Shape.TextFrame.TextRange.Paragraphs(p).Font.Italic
            .Font.Color.RGB = src.Shape.TextFrame.TextRange.Paragraphs(p).Font.Color.RGB
            .ParagraphFormat.Alignment = src.Shape.TextFrame.TextRange.Paragraphs(p).ParagraphFormat.Alignment
        End With
    Next p

    For k = 1 To 4                                        ' 1 haut, 2 gauche, 3 bas, 4 droite
        If src.Borders(k).Visible Then
            dst.Borders(k).Visible = -1
            dst.Borders(k).ForeColor.RGB = src.Borders(k).ForeColor.RGB
            dst.Borders(k).Weight = src.Borders(k).Weight
        Else
            dst.Borders(k).Visible = 0
        End If
    Next k
    Err.Clear
    On Error GoTo 0
End Sub

' Colonne ajoutée au détail : mise en forme de la colonne de gauche, fond de la ligne, texte noir, titre choisi.
Private Sub Rpt_FormaterColonneAjoutee(tbl As Object, pos As Long, titre As String)
    Dim i As Long

    tbl.Columns(pos).Width = 58                           ' assez large pour des titres comme "Pondération"
    For i = 1 To tbl.Rows.Count
        Rpt_CopierFormatCellule tbl.Cell(i, pos - 1), tbl.Cell(i, pos)
        On Error Resume Next
        If i > 1 Then tbl.Cell(i, pos).Shape.Fill.ForeColor.RGB = tbl.Cell(i, 1).Shape.Fill.ForeColor.RGB
        If i > 1 Then tbl.Cell(i, pos).Shape.TextFrame.TextRange.Font.Color.RGB = COULEUR_NOIR   ' pas la couleur d'exemple du voisin
        tbl.Cell(i, pos).Shape.TextFrame.TextRange.ParagraphFormat.Alignment = 2
        On Error GoTo 0
    Next i
    tbl.Cell(1, pos).Shape.TextFrame.TextRange.Text = titre
End Sub

' Remplit les pages une à une : 1) le tableau est adapté aux colonnes choisies, 2) une copie intacte de la diapo sert
' à créer les pages suivantes, 3) si le tableau descend trop bas, la dernière ligne passe à la page suivante.
' Retourne la liste des diapos utilisées.
Private Function Rpt_Paginer(sldDepart As Object, entetes As Variant, lignes As Collection, _
                             maxParPage As Long, mode As String, dateTitre As Date) As Collection

    Dim pages As Collection
    Dim sld As Object, sldModele As Object, shp As Object
    Dim colVersSel() As Long
    Dim idx As Long, nb As Long, k As Long, i As Long

    Set shp = Rpt_TableauRapport(sldDepart, mode)
    If shp Is Nothing Then Err.Raise 513, , "Tableau du modèle introuvable (diapo " & sldDepart.SlideIndex & ")."

    For i = sldDepart.Shapes.Count To 1 Step -1           ' tableau de référence hors diapo (ou autre tableau) : retiré
        If sldDepart.Shapes(i).HasTable Then
            If sldDepart.Shapes(i).Name <> shp.Name Then sldDepart.Shapes(i).Delete
        End If
    Next i
    Set shp = Rpt_TableauRapport(sldDepart, mode)

    colVersSel = Rpt_AdapterColonnes(shp, entetes, mode)
    Set sldModele = sldDepart.Duplicate.Item(1)           ' copie intacte (colonnes adaptées, lignes d'exemple)

    Set pages = New Collection
    idx = 1
    Do While idx <= lignes.Count
        If pages.Count = 0 Then
            Set sld = sldDepart
        Else
            Set sld = sldModele.Duplicate.Item(1)
            sld.MoveTo pages(pages.Count).SlideIndex + 1
        End If
        pages.Add sld

        nb = Rpt_RemplirPage(sld, entetes, lignes, idx, maxParPage, mode, colVersSel)
        idx = idx + nb
    Loop
    sldModele.Delete

    For k = 1 To pages.Count
        Rpt_SousTitre pages(k), dateTitre, k, pages.Count
    Next k

    Set Rpt_Paginer = pages
End Function

' Remplit le tableau d'une page. Retourne le nombre de lignes de données réellement placées.
Private Function Rpt_RemplirPage(sld As Object, entetes As Variant, lignes As Collection, idx As Long, _
                                 maxParPage As Long, mode As String, colVersSel() As Long) As Long

    Dim shp As Object, tbl As Object
    Dim ligne As Variant
    Dim nbSel As Long, nbMax As Long, nbPlaces As Long, i As Long, j As Long, s As Long
    Dim premiereEstTotal As Boolean
    Dim ligneModele As Long

    Set shp = Rpt_TableauRapport(sld, mode)
    Set tbl = shp.Table
    nbSel = UBound(entetes) + 1

    nbMax = lignes.Count - idx + 1
    If nbMax > maxParPage Then nbMax = maxParPage

    If mode = "DETAIL" Then
        If nbMax > tbl.Rows.Count - 1 Then nbMax = tbl.Rows.Count - 1     ' le modèle a 7 lignes de produits
        Do While tbl.Rows.Count - 1 > nbMax
            tbl.Rows(tbl.Rows.Count).Delete
        Loop
    Else
        ligne = lignes(idx)
        premiereEstTotal = (UCase(Left(CStr(ligne(0)), 5)) = "TOTAL")
        If Not premiereEstTotal Then tbl.Rows(2).Delete   ' la ligne de total du modèle ne sert que sur la 1re page
        ligneModele = tbl.Rows.Count                      ' ligne de produit du modèle (mise en forme à copier)
        Do While tbl.Rows.Count - 1 < nbMax
            tbl.Rows.Add                                  ' PowerPoint ajoute une ligne vide : on lui copie la mise en forme du modèle
            For j = 1 To tbl.Columns.Count
                Rpt_CopierFormatCellule tbl.Cell(ligneModele, j), tbl.Cell(tbl.Rows.Count, j)
            Next j
        Loop
        Do While tbl.Rows.Count - 1 > nbMax
            tbl.Rows(tbl.Rows.Count).Delete
        Loop
    End If

    For i = 1 To nbMax
        ligne = lignes(idx + i - 1)
        For j = 1 To tbl.Columns.Count
            s = colVersSel(j)
            If s > 0 Then Rpt_EcrireCelluleCorps tbl.Cell(i + 1, j), CStr(ligne(s - 1)), CStr(ligne(nbSel)), j, CStr(entetes(s - 1)), mode
        Next j
        On Error Resume Next
        tbl.Rows(i + 1).Height = hauteurLigneModele
        On Error GoTo 0
    Next i

    ' Contrôle de débordement : on retire des lignes tant que le tableau descend trop bas
    nbPlaces = nbMax
    Do While nbPlaces > 1 And Rpt_BasTableau(shp) > LIMITE_BAS
        tbl.Rows(nbPlaces + 1).Delete
        nbPlaces = nbPlaces - 1
    Loop

    Rpt_RemplirPage = nbPlaces
End Function

' Écrit une cellule de données en gardant la mise en forme du modèle (police, taille, fond, bordures).
' Couleurs recalculées : VL, perf. Sj. et seuils (détail) ; gains et perfs (remboursés) ; coupons en bleu.
Private Sub Rpt_EcrireCelluleCorps(cel As Object, ByVal txt As String, ByVal isin As String, ByVal j As Long, _
                                   ByVal titre As String, ByVal mode As String)
    Dim tr As Object
    Dim t As String, cleColonne As String
    Dim couleur As Long

    Set tr = cel.Shape.TextFrame.TextRange

    If j = 1 Then                                         ' produit : nom en gras, ISIN en petit gris dessous
        Rpt_EcrireParagraphe tr, 1, Rpt_Nettoyer(txt)
        If tr.Paragraphs.Count >= 2 Then Rpt_EcrireParagraphe tr, 2, isin
        ' Produit Capital Garanti : nom en vert (l'ISIN et les autres produits gardent la couleur du modèle)
        If CG_EN_VERT And mode = "DETAIL" And Not produitsCG Is Nothing Then
            If produitsCG.Exists(UCase(Trim(isin))) Then tr.Paragraphs(1).Font.Color.RGB = COULEUR_VERT
        End If
        Exit Sub
    End If

    tr.Text = txt
    t = UCase(Trim(titre))
    If mode = "DETAIL" Then
        cleColonne = Rpt_CleColonne(titre)
        If COUPONS_EN_BLEU And (cleColonne = "COUPON_FORMULE" Or cleColonne = "COUPONS_RECUS") Then tr.Font.Color.RGB = COULEUR_BLEU
        If Left(t, 8) = "VL VENTE" Or Left(t, 8) = "VL ACHAT" Or Left(t, 8) = "PERF. SJ" Or Left(t, 5) = "SEUIL" Then
            couleur = Rpt_CouleurDetail(titre, txt)
            If couleur < 0 Then couleur = COULEUR_NOIR
            tr.Font.Color.RGB = couleur
        End If
    ElseIf Left(t, 4) = "GAIN" Or Left(t, 4) = "PERF" Then
        If Rpt_EstNombre(txt) Then
            If Rpt_Valeur(txt) < 0 Then tr.Font.Color.RGB = COULEUR_ROUGE Else tr.Font.Color.RGB = COULEUR_VERT
        End If
    End If
End Sub

' Bas réel du tableau : haut + somme des hauteurs de lignes (plus fiable que la hauteur de la forme)
Private Function Rpt_BasTableau(shp As Object) As Single
    Dim i As Long
    Dim total As Single

    On Error Resume Next
    For i = 1 To shp.Table.Rows.Count
        total = total + shp.Table.Rows(i).Height
    Next i
    On Error GoTo 0
    If total < shp.Height Then total = shp.Height
    Rpt_BasTableau = shp.Top + total
End Function

' Couleur d'une valeur du détail selon sa colonne (-1 = inchangée) :
'   VL : rouge sous SEUIL_VL_ROUGE, vert sinon | Perf. Sj. : rouge si négatif, vert sinon | Seuils : vert si négatif
Private Function Rpt_CouleurDetail(nomCol As String, txt As String) As Long
    Dim titre As String

    Rpt_CouleurDetail = -1
    If Not Rpt_EstNombre(txt) Then Exit Function
    titre = UCase(Trim(nomCol))

    If Left(titre, 8) = "VL VENTE" Or Left(titre, 8) = "VL ACHAT" Then   ' VL : rouge sous 100%, vert sinon
        If Rpt_Valeur(txt) < SEUIL_VL_ROUGE Then Rpt_CouleurDetail = COULEUR_ROUGE Else Rpt_CouleurDetail = COULEUR_VERT
    ElseIf Left(titre, 8) = "PERF. SJ" Then              ' performance du sous-jacent : rouge si négative
        If Rpt_Valeur(txt) < 0 Then Rpt_CouleurDetail = COULEUR_ROUGE Else Rpt_CouleurDetail = COULEUR_VERT
    ElseIf Left(titre, 5) = "SEUIL" Then                 ' seuils : vert quand ils sont sous le niveau actuel
        If Rpt_Valeur(txt) < 0 Then Rpt_CouleurDetail = COULEUR_VERT
    End If
End Function

'======================================================================
' 7) OUTILS
'======================================================================

' Première cellule de la plage dont le texte commence par "debut" (majuscules, sans retours à la ligne)
Private Function Rpt_Trouver(ws As Worksheet, debut As String, r1 As Long, r2 As Long, c1 As Long, c2 As Long) As Range
    Dim r As Long, c As Long
    Dim d As String

    d = UCase(debut)
    For r = r1 To r2
        For c = c1 To c2
            If Left(UCase(Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, c)))), Len(d)) = d Then
                Set Rpt_Trouver = ws.Cells(r, c)
                Exit Function
            End If
        Next c
    Next r
End Function

' Première cellule de la plage dont le texte contient "morceau"
Private Function Rpt_TrouverContient(ws As Worksheet, morceau As String, r1 As Long, r2 As Long, c1 As Long, c2 As Long) As Range
    Dim r As Long, c As Long
    Dim m As String

    m = UCase(morceau)
    For r = r1 To r2
        For c = c1 To c2
            If InStr(UCase(Rpt_Texte(ws.Cells(r, c))), m) > 0 Then
                Set Rpt_TrouverContient = ws.Cells(r, c)
                Exit Function
            End If
        Next c
    Next r
End Function

' Texte sur une seule ligne
Private Function Rpt_Nettoyer(ByVal t As String) As String
    t = Replace(t, Chr(11), " ")
    t = Replace(t, Chr(13), " ")
    t = Replace(t, Chr(10), " ")
    Do While InStr(t, "  ") > 0                          ' "Encours  Actuel" -> "Encours Actuel"
        t = Replace(t, "  ", " ")
    Loop
    Rpt_Nettoyer = Trim(t)
End Function

' "101,30%", "-13.03%", "1 234,5" -> vrai ; "NR", "-", "100%CG" -> faux
Private Function Rpt_EstNombre(txt As String) As Boolean
    Dim s As String
    Dim i As Long
    Dim aChiffre As Boolean

    s = Rpt_Propre(txt)
    If s = "" Then Exit Function
    For i = 1 To Len(s)
        Select Case Mid(s, i, 1)
            Case "0" To "9": aChiffre = True
            Case ".", "-", "+"
            Case Else: Exit Function
        End Select
    Next i
    Rpt_EstNombre = aChiffre
End Function

Private Function Rpt_Valeur(txt As String) As Double
    Rpt_Valeur = Val(Rpt_Propre(txt))                     ' Val lit toujours le point comme séparateur décimal
End Function

Private Function Rpt_Propre(txt As String) As String
    Dim s As String
    s = Replace(txt, "%", "")
    s = Replace(s, " ", "")
    s = Replace(s, Chr(160), "")
    s = Replace(s, ",", ".")
    Rpt_Propre = s
End Function

